#include "test_harness.h"

#include <level_zero/ze_api.h>

#include <cstdio>
#include <vector>

ARCJET_TEST(level_zero_detects_arrow_lake_arc) {
  ze_result_t rc = zeInit(ZE_INIT_FLAG_GPU_ONLY);
  ASSERT_EQ(rc, ZE_RESULT_SUCCESS);

  uint32_t driver_count = 0;
  ASSERT_EQ(zeDriverGet(&driver_count, nullptr), ZE_RESULT_SUCCESS);
  ASSERT_TRUE(driver_count > 0);

  std::vector<ze_driver_handle_t> drivers(driver_count);
  ASSERT_EQ(zeDriverGet(&driver_count, drivers.data()), ZE_RESULT_SUCCESS);

  bool found_arc = false;
  for (auto drv : drivers) {
    uint32_t dev_count = 0;
    if (zeDeviceGet(drv, &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) {
      continue;
    }
    std::vector<ze_device_handle_t> devs(dev_count);
    ASSERT_EQ(zeDeviceGet(drv, &dev_count, devs.data()), ZE_RESULT_SUCCESS);
    for (auto dev : devs) {
      ze_device_properties_t props{};
      props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
      ASSERT_EQ(zeDeviceGetProperties(dev, &props), ZE_RESULT_SUCCESS);
      std::printf("L0 device: %s (vendor=0x%04x, device=0x%04x)\n",
                  props.name, props.vendorId, props.deviceId);
      if (props.vendorId == 0x8086 && props.deviceId == 0x7d51) {
        found_arc = true;
      }
    }
  }
  ASSERT_TRUE(found_arc);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
