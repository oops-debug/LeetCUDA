#!/usr/bin/env python3
"""Model scalar shared-memory accesses in Chapter 7's transpose tile."""

from collections import defaultdict


def conflict_degree(words):
    """Return the largest number of distinct 32-bit words in a bank."""
    banks = defaultdict(set)
    for word in words:
        banks[word % 32].add(word)
    return max(map(len, banks.values()))


def degrees(rows_per_thread, pad):
    width = 16 + pad
    stores, loads = set(), set()
    for warp_start in range(0, 16 * 16, 32):
        coords = [(tid % 16, tid // 16) for tid in range(warp_start, warp_start + 32)]
        for offset in range(rows_per_thread):
            stores.add(conflict_degree(
                (ty * rows_per_thread + offset) * width + tx for tx, ty in coords
            ))
            loads.add(conflict_degree(
                (tx * rows_per_thread + offset) * width + ty for tx, ty in coords
            ))
    return sorted(stores), sorted(loads)


if __name__ == "__main__":
    print("rows/thread  PAD  tile    store degree(s)  load degree(s)")
    for rows, pad in [(4, 0), (4, 1), (4, 2), (4, 4), (2, 1)]:
        stores, loads = degrees(rows, pad)
        print(f"{rows:>11}  {pad:>3}  {rows * 16}x{16 + pad}  {str(stores):>15}  {loads}")
