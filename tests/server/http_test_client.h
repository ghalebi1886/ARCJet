#pragma once
// Small shared helpers for the picture-request tests: a blocking HTTP client and a tokenizer that
// knows the Qwen4 media control tokens (the byte fallback does not, so a "typed placeholder stays
// text" check against it would prove nothing).

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

#include "test_harness.h"
#include "tokenizer.h"

namespace arcjet_test {

inline int connect_localhost(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
#ifdef SO_NOSIGPIPE
  int yes = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

inline bool send_text(int fd, const std::string& s) {
  size_t sent = 0;
  while (sent < s.size()) {
#ifdef MSG_NOSIGNAL
    const ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

inline std::string post_text(const std::string& path, const std::string& body) {
  return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n" +
         "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
         "\r\n\r\n" + body;
}

struct HttpReply {
  int status = 0;
  std::string headers;
  std::string body;
};

inline HttpReply read_reply(int fd) {
  std::string raw;
  char buf[8192];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  HttpReply r;
  const size_t end = raw.find("\r\n\r\n");
  if (end == std::string::npos) return r;
  r.headers = raw.substr(0, end);
  r.body = raw.substr(end + 4);
  const size_t sp = r.headers.find(' ');
  if (sp != std::string::npos) r.status = std::atoi(r.headers.c_str() + sp + 1);
  return r;
}

inline HttpReply http_post(uint16_t port, const std::string& path, const std::string& body) {
  const int fd = connect_localhost(port);
  if (fd < 0) return {};
  (void)send_text(fd, post_text(path, body));
  HttpReply r = read_reply(fd);
  ::close(fd);
  return r;
}

inline HttpReply http_get(uint16_t port, const std::string& path) {
  const int fd = connect_localhost(port);
  if (fd < 0) return {};
  (void)send_text(fd, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  HttpReply r = read_reply(fd);
  ::close(fd);
  return r;
}

/// 256 byte tokens plus the Qwen4 turn and media control tokens and structural tags.
inline arcjet::server::BpeTokenizer make_media_tokenizer() {
  auto utf8 = [](uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };
  std::string j = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    std::string ch = plain ? utf8(b) : utf8(256 + extra++);  // the GPT-2 byte alphabet
    if (ch == "\"" || ch == "\\") ch.insert(0, "\\");
    if (b > 0) j += ",";
    j += "\"" + ch + "\":" + std::to_string(b);
  }
  j += R"(},"merges":[]},"added_tokens":[)";
  const std::pair<uint32_t, const char*> special[] = {
      {248044, "<|endoftext|>"},  {248045, "<|im_start|>"},   {248046, "<|im_end|>"},
      {248053, "<|vision_start|>"}, {248054, "<|vision_end|>"}, {248055, "<|vision_pad|>"},
      {248056, "<|image_pad|>"},  {248057, "<|video_pad|>"}};
  const std::pair<uint32_t, const char*> tags[] = {
      {248058, "<tool_call>"},      {248059, "</tool_call>"}, {248066, "<tool_response>"},
      {248067, "</tool_response>"}, {248068, "<think>"},      {248069, "</think>"}};
  auto add = [&j](const std::pair<uint32_t, const char*>& t, const char* flag) {
    if (j.back() != '[') j += ",";
    j += "{\"id\":" + std::to_string(t.first) + ",\"content\":\"" + t.second +
         "\",\"special\":" + flag + "}";
  };
  for (const auto& t : special) add(t, "true");
  for (const auto& t : tags) add(t, "false");
  j += "]}";
  auto r = arcjet::server::BpeTokenizer::load_from_json_string(j);
  if (!r.ok()) throw AssertionFailure("tokenizer: " + r.message());
  return std::move(r.value());
}

}  // namespace arcjet_test
