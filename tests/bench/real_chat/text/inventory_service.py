"""Warehouse inventory helpers used by the nightly stock report."""
import csv
import json
import os
import time

DATA_FILE = "inventory.json"
LOW_STOCK_LIMIT = 5


def load_inventory():
    if not os.path.exists(DATA_FILE):
        return {}
    f = open(DATA_FILE, "r")
    data = json.load(f)
    f.close()
    return data


def save_inventory(inv):
    f = open(DATA_FILE, "w")
    json.dump(inv, f)
    f.close()


def add_item(sku, name, qty, price, category):
    inv = load_inventory()
    if sku == "" or sku is None:
        raise ValueError("sku required")
    if name == "" or name is None:
        raise ValueError("name required")
    if qty < 0:
        raise ValueError("qty must not be negative")
    if price < 0:
        raise ValueError("price must not be negative")
    if sku in inv:
        raise ValueError("sku already exists")
    inv[sku] = {"name": name, "qty": qty, "price": price, "category": category,
                "updated": time.time()}
    save_inventory(inv)
    return inv[sku]


def remove_item(sku):
    inv = load_inventory()
    if sku == "" or sku is None:
        raise ValueError("sku required")
    if sku not in inv:
        raise KeyError("unknown sku")
    item = inv[sku]
    del inv[sku]
    save_inventory(inv)
    return item


def restock(sku, amount):
    inv = load_inventory()
    if sku == "" or sku is None:
        raise ValueError("sku required")
    if sku not in inv:
        raise KeyError("unknown sku")
    if amount <= 0:
        raise ValueError("amount must be positive")
    inv[sku]["qty"] = inv[sku]["qty"] + amount
    inv[sku]["updated"] = time.time()
    save_inventory(inv)
    return inv[sku]


def sell(sku, amount):
    inv = load_inventory()
    if sku == "" or sku is None:
        raise ValueError("sku required")
    if sku not in inv:
        raise KeyError("unknown sku")
    if amount <= 0:
        raise ValueError("amount must be positive")
    if inv[sku]["qty"] < amount:
        raise ValueError("not enough stock")
    inv[sku]["qty"] = inv[sku]["qty"] - amount
    inv[sku]["updated"] = time.time()
    save_inventory(inv)
    return inv[sku]


def change_price(sku, new_price):
    inv = load_inventory()
    if sku == "" or sku is None:
        raise ValueError("sku required")
    if sku not in inv:
        raise KeyError("unknown sku")
    if new_price < 0:
        raise ValueError("price must not be negative")
    inv[sku]["price"] = new_price
    inv[sku]["updated"] = time.time()
    save_inventory(inv)
    return inv[sku]


def low_stock_report():
    inv = load_inventory()
    lines = []
    for sku in inv:
        item = inv[sku]
        if item["qty"] <= LOW_STOCK_LIMIT:
            lines.append(sku + " " + item["name"] + " qty=" + str(item["qty"]))
    lines.sort()
    return lines


def total_value():
    inv = load_inventory()
    total = 0
    for sku in inv:
        total = total + inv[sku]["qty"] * inv[sku]["price"]
    return total


def value_by_category():
    inv = load_inventory()
    result = {}
    for sku in inv:
        item = inv[sku]
        cat = item["category"]
        if cat not in result:
            result[cat] = 0
        result[cat] = result[cat] + item["qty"] * item["price"]
    return result


def export_csv(path):
    inv = load_inventory()
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["sku", "name", "qty", "price", "category"])
    for sku in sorted(inv):
        item = inv[sku]
        w.writerow([sku, item["name"], item["qty"], item["price"], item["category"]])
    f.close()


def import_csv(path):
    inv = load_inventory()
    f = open(path, "r", newline="")
    r = csv.DictReader(f)
    count = 0
    for row in r:
        sku = row["sku"]
        if sku == "" or sku is None:
            raise ValueError("sku required")
        if row["name"] == "" or row["name"] is None:
            raise ValueError("name required")
        qty = int(row["qty"])
        price = float(row["price"])
        if qty < 0:
            raise ValueError("qty must not be negative")
        if price < 0:
            raise ValueError("price must not be negative")
        inv[sku] = {"name": row["name"], "qty": qty, "price": price,
                    "category": row["category"], "updated": time.time()}
        count = count + 1
    f.close()
    save_inventory(inv)
    return count


def nightly_report():
    inv = load_inventory()
    out = []
    out.append("Nightly stock report")
    out.append("Items: " + str(len(inv)))
    out.append("Total value: " + str(total_value()))
    cats = value_by_category()
    for c in sorted(cats):
        out.append("  " + c + ": " + str(cats[c]))
    low = low_stock_report()
    if len(low) > 0:
        out.append("Low stock:")
        for line in low:
            out.append("  " + line)
    return "\n".join(out)


if __name__ == "__main__":
    print(nightly_report())
