#!/usr/bin/env python3
"""
Pure-Python SPSS System File (.sav, $FL2 / $FL3) Binary Reader.
Zero C dependencies; handles endianness detection, variable & extension records (including
long variable names subtype 13 and very-long strings subtype 14), and $FL2 bytecode /
$FL3 ZLIB decompression directly into a pandas DataFrame.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np
import pandas as pd


def _decompress_fl3_zlib(buf: bytes, pos: int) -> bytes:
    """Decompress SPSS $FL3 ZSAV data section (header + trailer + zlib blocks)."""
    zhead_ofs, ztail_ofs, ztail_len = struct.unpack_from("<QQQ", buf, pos)
    _ = (zhead_ofs, ztail_len)
    # Trailer contains block descriptors (24 bytes header, then N * 24-byte descriptors)
    bias, zero, block_size, n_blocks = struct.unpack_from("<qqii", buf, ztail_ofs)
    _ = (bias, zero, block_size)
    out_chunks: list[bytes] = []
    desc_pos = ztail_ofs + 24
    for _ in range(n_blocks):
        uncomp_ofs, comp_ofs, uncomp_sz, comp_sz = struct.unpack_from("<qqii", buf, desc_pos)
        _ = (uncomp_ofs, uncomp_sz)
        comp_blob = buf[comp_ofs : comp_ofs + comp_sz]
        out_chunks.append(zlib.decompress(comp_blob))
        desc_pos += 24
    return b"".join(out_chunks)


def read_spss_sav_bytes(buf: bytes) -> pd.DataFrame:
    """Parse an SPSS .sav binary buffer into a pandas DataFrame."""
    magic = buf[:4]
    if magic not in (b"$FL2", b"$FL3"):
        raise ValueError(f"Not an SPSS .sav file (magic={magic!r})")

    layout_le = struct.unpack_from("<i", buf, 64)[0]
    endian = "<" if layout_le in (2, 3) else ">"

    nominal_case_size, compression, _weight_idx, ncases = struct.unpack_from(f"{endian}iiii", buf, 68)
    bias = struct.unpack_from(f"{endian}d", buf, 84)[0]

    pos = 176
    slot_specs: list[tuple[str, int]] = []  # (short_name, var_type: 0=num, >0=str_head_len, -1=str_cont)
    long_name_map: dict[str, str] = {}

    while pos < len(buf):
        (rec_type,) = struct.unpack_from(f"{endian}i", buf, pos)
        pos += 4

        if rec_type == 2:
            var_type, has_label, n_miss, _pfmt, _wfmt, raw_name = struct.unpack_from(
                f"{endian}iiiii8s", buf, pos
            )
            pos += 28
            short_name = raw_name.decode("latin1", errors="replace").strip()
            slot_specs.append((short_name, var_type))
            if has_label == 1:
                (lbl_len,) = struct.unpack_from(f"{endian}i", buf, pos)
                pos += 4 + ((lbl_len + 3) // 4) * 4
            if n_miss != 0:
                cnt_miss = 2 if n_miss == -2 else (3 if n_miss == -3 else abs(n_miss))
                pos += 8 * cnt_miss

        elif rec_type == 3:
            (lbl_count,) = struct.unpack_from(f"{endian}i", buf, pos)
            pos += 4
            for _ in range(lbl_count):
                pos += 8  # 8-byte value
                str_len = buf[pos]
                # In SPSS .sav Record Type 3, (1 + str_len) is space-padded to an 8-byte boundary!
                padded = ((1 + str_len + 7) // 8) * 8
                pos += padded
            # Must be followed by rec_type == 4
            (rt4,) = struct.unpack_from(f"{endian}i", buf, pos)
            if rt4 == 4:
                pos += 4
                (v_count,) = struct.unpack_from(f"{endian}i", buf, pos)
                pos += 4 + 4 * v_count

        elif rec_type == 4:
            (v_count,) = struct.unpack_from(f"{endian}i", buf, pos)
            pos += 4 + 4 * v_count

        elif rec_type == 6:
            (n_lines,) = struct.unpack_from(f"{endian}i", buf, pos)
            pos += 4 + 80 * n_lines

        elif rec_type == 7:
            subtype, elem_sz, elem_cnt = struct.unpack_from(f"{endian}iii", buf, pos)
            pos += 12
            payload_len = elem_sz * elem_cnt
            payload = buf[pos : pos + payload_len]
            pos += payload_len
            if subtype == 13:
                txt = payload.decode("latin1", errors="replace")
                for pair in txt.split("\t"):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        k_s, v_s = k.strip(), v.strip()
                        if k_s and v_s:
                            long_name_map[k_s] = v_s

        elif rec_type == 999:
            pos += 4  # skip 4-byte zero filler
            break
        else:
            raise ValueError(f"Unknown SPSS dictionary record type {rec_type} at offset {pos - 4}")

    n_slots = len(slot_specs) if len(slot_specs) > 0 else nominal_case_size

    # Group slots into logical variables (numeric = 1 slot; string = head slot + continuation -1 slots)
    vars_meta: list[tuple[str, bool, int, int]] = []  # (final_name, is_numeric, start_slot, n_slots_span)
    idx = 0
    while idx < n_slots:
        sname, vtype = slot_specs[idx]
        fname = long_name_map.get(sname, sname)
        if vtype == 0:
            vars_meta.append((fname, True, idx, 1))
            idx += 1
        elif vtype > 0:
            end_idx = idx + 1
            while end_idx < n_slots and slot_specs[end_idx][1] == -1:
                end_idx += 1
            vars_meta.append((fname, False, idx, end_idx - idx))
            idx = end_idx
        else:
            idx += 1

    data_buf = _decompress_fl3_zlib(buf, pos) if compression == 2 else buf[pos:]

    if compression == 0:
        row_bytes = n_slots * 8
        n_rows = len(data_buf) // row_bytes if ncases < 0 else min(ncases, len(data_buf) // row_bytes)
        raw_f64 = np.frombuffer(data_buf[: n_rows * row_bytes], dtype=f"{endian}f8").reshape(n_rows, n_slots)
        raw_b8 = np.frombuffer(data_buf[: n_rows * row_bytes], dtype="S8").reshape(n_rows, n_slots)
    else:
        # Bytecode decompression ($FL2 or decompressed $FL3)
        est_rows = max(ncases, 1024)
        num_slots_list: list[np.ndarray] = []
        str_slots_list: list[list[bytes]] = []
        is_slot_str = np.zeros(n_slots, dtype=bool)
        for _fn, is_num, st, sp in vars_meta:
            if not is_num:
                is_slot_str[st : st + sp] = True
        any_strings = bool(np.any(is_slot_str))

        num_mat = np.full((est_rows, n_slots), np.nan, dtype=np.float64)
        str_mat: list[list[bytes]] = [[b"        "] * n_slots for _ in range(est_rows)] if any_strings else []

        dpos = 0
        dlen = len(data_buf)
        ctrl_bytes = b""
        c_idx = 8
        r_idx = 0
        s_idx = 0
        eof_hit = False
        f8_struct = struct.Struct(f"{endian}d")

        while not eof_hit:
            if ncases >= 0 and r_idx >= ncases:
                break
            if c_idx >= 8:
                if dpos + 8 > dlen:
                    break
                ctrl_bytes = data_buf[dpos : dpos + 8]
                dpos += 8
                c_idx = 0
            code = ctrl_bytes[c_idx]
            c_idx += 1
            if code == 0:
                continue
            if code == 252:
                eof_hit = True
                break

            if r_idx >= len(num_mat):
                grow = max(len(num_mat) // 2, 1024)
                num_mat = np.vstack([num_mat, np.full((grow, n_slots), np.nan, dtype=np.float64)])
                if any_strings:
                    str_mat.extend([[b"        "] * n_slots for _ in range(grow)])

            if 1 <= code <= 251:
                num_mat[r_idx, s_idx] = float(code) - bias
            elif code == 253:
                if dpos + 8 > dlen:
                    eof_hit = True
                    break
                lit = data_buf[dpos : dpos + 8]
                dpos += 8
                if any_strings and is_slot_str[s_idx]:
                    str_mat[r_idx][s_idx] = lit
                else:
                    num_mat[r_idx, s_idx] = f8_struct.unpack(lit)[0]
            elif code == 254:
                if any_strings and is_slot_str[s_idx]:
                    str_mat[r_idx][s_idx] = b"        "
                else:
                    num_mat[r_idx, s_idx] = 0.0
            elif code == 255:
                if any_strings and is_slot_str[s_idx]:
                    str_mat[r_idx][s_idx] = b""
                else:
                    num_mat[r_idx, s_idx] = np.nan

            s_idx += 1
            if s_idx == n_slots:
                s_idx = 0
                r_idx += 1

        _ = (num_slots_list, str_slots_list)
        n_rows = r_idx
        raw_f64 = num_mat[:n_rows]
        raw_b8 = str_mat[:n_rows]  # type: ignore[assignment]

    cols_out: dict[str, Any] = {}
    for fname, is_num, st, sp in vars_meta:
        if is_num:
            arr = raw_f64[:, st].copy()
            # Guard extreme negative SPSS SYSMIS float (-1.7976931348623157e+308)
            arr[arr < -1e300] = np.nan
            cols_out[fname] = arr
        else:
            if compression == 0:
                joined = [
                    b"".join(raw_b8[r, st : st + sp]).decode("latin1", errors="replace").rstrip()
                    for r in range(n_rows)
                ]
            else:
                joined = [
                    b"".join(raw_b8[r][st : st + sp]).decode("latin1", errors="replace").rstrip()
                    for r in range(n_rows)
                ]
            cols_out[fname] = joined

    return pd.DataFrame(cols_out)
