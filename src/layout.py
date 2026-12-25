"""Train a per-layer CSR layout from the target tokenizer's frozen training sessions."""
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
import numpy as np

SOURCES = ("open-swe", "terminalbench-atif", "openresearcher", "toucan", "tau2")


def hashes(tokens, multipliers, pad, eos=None, token_map=None):
    ids = np.asarray(tokens, dtype=np.int64)
    if token_map is not None:
        ids = token_map[ids]
    value = np.zeros(len(ids), dtype=np.int64)
    crossed = np.zeros(len(ids), dtype=bool)
    for lag, multiplier in enumerate(multipliers):
        prior = np.full(len(ids), pad, dtype=np.int64)
        if lag < len(ids):
            prior[lag:] = ids[:len(ids)-lag]
        if eos is not None:
            prior[crossed] = pad
            if lag:
                crossed |= prior == eos
        value ^= prior * np.int64(multiplier)
        if lag:
            yield lag-1, value


def encode(primes, groups):
    from engram_attach.packing import group_words
    start = d = l = w = group_base = 0
    front = 8 * sum(map(len, groups))
    tail = front
    headers, dirs, lows, words = [], [], [], []
    for order, keys in enumerate(groups):
        sizes = primes[order*8:order*8+8]
        keys = keys[np.argsort(keys % sizes[0])]
        bits = max(1, (len(keys)-1).bit_length())
        for head, size in enumerate(sizes):
            rows = keys % size
            order_ids = np.argsort(rows)
            sorted_rows = rows[order_ids]
            if np.any(np.diff(sorted_rows) <= 0):
                raise ValueError("selected groups share rows")
            directory = np.searchsorted(sorted_rows, np.arange(0, (size+255)//256+1)*256).astype('i4')
            headers.append([size,start,d,l,w,bits,group_base,tail])
            dirs.append(directory)
            lows.append(sorted_rows.astype('u1'))
            if head:
                packed = group_words(order_ids.astype('u4'), bits)
                words.append(packed)
                w += len(packed)
            d += len(directory)
            l += len(keys)
            start += size
            tail += size-len(keys)
        group_base += len(keys)
    return dict(meta=np.array(headers,'i4'), directory=np.concatenate(dirs), low=np.concatenate(lows),
                packed=np.concatenate(words), groups=np.int64(group_base), sizes=np.array(primes,'i8'))


def locate(rows, index, width):
    rows = np.asarray(rows, dtype=np.int64)
    per = 2048//width
    if index is None:
        return rows//per, rows%per*width
    meta = index['meta']
    head = np.searchsorted(meta[:,1],rows,side='right')-1
    blocks, offsets = np.empty_like(rows), np.empty_like(rows)
    for h in np.unique(head):
        n,start,d,l,w,bits,base,tail = map(int,meta[h])
        where = head==h
        local = rows[where]-start
        directory = index['directory'][d:d+(n+255)//256+1]
        # Reconstruct selected logical row IDs on CPU only for startup probes/hot rows.
        picked = (np.repeat(np.arange(len(directory)-1,dtype='i8'),np.diff(directory))*256
                  + index['low'][l:l+directory[-1]])
        rank = np.searchsorted(picked,local)
        hit = (rank<len(picked))
        hit[hit] &= picked[rank[hit]]==local[hit]
        slots = tail + local - rank - 8*int(index['groups'])
        b = int(index['groups'])+slots//per
        off = slots%per*width
        a = rank[hit]
        if h%8:
            bit = a*bits
            word = w+bit//32
            buf = index['packed']
            a = ((buf[word].astype('u8') | (buf[word+1].astype('u8')<<32)) >> (bit%32).astype('u8')) & ((1<<bits)-1)
        b[hit] = base+a
        off[hit] = h%8*width
        blocks[where], offsets[where] = b, off
    return blocks, offsets
