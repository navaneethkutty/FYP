"""
ethernet_streamer.py — Laptop Ethernet UDP Stock Data Streamer for Nexys A7 FPGA

Reads market data CSV / binary files stored in PC laptop memory, quantizes
prices into Q8.24 fixed-point format, packages records into UDP payloads,
and streams them over Ethernet to the Nexys A7 FPGA at up to 100 Mbps line rate.

Usage:
    python3 ethernet_streamer.py --target-ip 192.168.1.50 --port 12345 --mode mock
    python3 ethernet_streamer.py --target-ip 192.168.1.50 --port 12345 --mode file --binfile data/testing/processed/klines.bin
"""

import argparse
import math
import struct
import socket
import sys
import time
from pathlib import Path

# Add src to python path for local imports
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

try:
    from fixed_point import quantize
except ImportError:
    # Standalone Q8.24 fallback
    def quantize(values):
        import numpy as np
        scaled = np.round(np.array(values, dtype=np.float64) * (1 << 24))
        q_min = -(1 << 31)
        q_max = (1 << 31) - 1
        saturated = np.clip(scaled, q_min, q_max)
        return saturated.astype(np.int32), np.zeros_like(saturated, dtype=bool)


def build_udp_stock_payload(seq_num: int, flags: int, spot_q824: int, futures_q824: int) -> bytes:
    """
    Encapsulates a stock frame into a 13-byte binary UDP payload:
    - Bytes 0-3 : Sequence Number (int32 Big-Endian)
    - Byte 4    : Flags (uint8)
    - Bytes 5-8 : Spot Price (int32 Q8.24 Big-Endian)
    - Bytes 9-12: Futures Price (int32 Q8.24 Big-Endian)
    """
    return struct.pack(">IBii", seq_num & 0xFFFFFFFF, flags & 0xFF, spot_q824, futures_q824)


def stream_mock_data(target_ip: str, port: int, delay_sec: float, total_packets: int):
    """
    Generates synthetic stock price walk (BTC spot & futures) and streams UDP packets.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if target_ip == "255.255.255.255":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    print(f"[*] Starting MOCK Ethernet Stock Streamer to {target_ip}:{port}...")
    print(f"[*] Total Packets: {total_packets if total_packets > 0 else 'Infinite'}")
    print(f"[*] Inter-packet delay: {delay_sec * 1000:.3f} ms")

    seq = 0
    base_spot = 65000.0
    base_futures = 65050.0

    try:
        while total_packets == 0 or seq < total_packets:
            seq += 1
            # Generate simulated price variation
            spot_val = base_spot + 100.0 * math.sin(seq * 0.05)
            futures_val = base_futures + 105.0 * math.sin(seq * 0.05 + 0.01)

            # Take natural log and quantize to Q8.24 fixed-point
            log_spot = math.log(spot_val)
            log_futures = math.log(futures_val)

            spot_q, _ = quantize([log_spot])
            futures_q, _ = quantize([log_futures])

            flags = 0x03  # Both spot and futures valid
            payload = build_udp_stock_payload(seq, flags, int(spot_q[0]), int(futures_q[0]))

            sock.sendto(payload, (target_ip, port))

            if seq % 1000 == 0:
                print(f"[+] Sent Packet {seq}: Spot=0x{spot_q[0] & 0xFFFFFFFF:08X} ({spot_val:.2f}), Futures=0x{futures_q[0] & 0xFFFFFFFF:08X} ({futures_val:.2f})")

            if delay_sec > 0:
                time.sleep(delay_sec)

    except KeyboardInterrupt:
        print("\n[*] Streaming stopped by user.")
    finally:
        sock.close()


def stream_binary_file(target_ip: str, port: int, binfile: Path, delay_sec: float):
    """
    Reads preprocessed klines.bin binary file and streams it line-rate over Ethernet.
    klines.bin format: 9-byte records (1 byte flags, 4 bytes spot Q8.24 LE, 4 bytes futures Q8.24 LE)
    """
    if not binfile.exists():
        print(f"[!] Error: Binary file not found at {binfile}")
        print("[!] Please run `python src/preprocess_klines.py` first.")
        sys.exit(1)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if target_ip == "255.255.255.255":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    file_bytes = binfile.read_bytes()
    num_records = len(file_bytes) // 9
    print(f"[*] Loaded binary file: {binfile} ({num_records:,} records)")
    print(f"[*] Streaming to {target_ip}:{port} at Fast Ethernet rate...")

    seq = 0
    start_time = time.time()

    try:
        for offset in range(0, len(file_bytes), 9):
            if offset + 9 > len(file_bytes):
                break

            seq += 1
            flags = file_bytes[offset]
            # klines.bin uses Little-Endian Q8.24 int32
            spot_q = struct.unpack("<i", file_bytes[offset + 1 : offset + 5])[0]
            futures_q = struct.unpack("<i", file_bytes[offset + 5 : offset + 9])[0]

            # Re-pack into Big-Endian network UDP payload
            payload = build_udp_stock_payload(seq, flags, spot_q, futures_q)
            sock.sendto(payload, (target_ip, port))

            if seq % 10000 == 0:
                elapsed = time.time() - start_time
                rate = seq / elapsed if elapsed > 0 else 0
                print(f"[+] Sent {seq:,} records | Rate: {rate:,.0f} pkts/sec")

            if delay_sec > 0:
                time.sleep(delay_sec)

    except KeyboardInterrupt:
        print("\n[*] Streaming stopped by user.")
    finally:
        sock.close()
        elapsed = time.time() - start_time
        print(f"[*] Completed streaming {seq:,} records in {elapsed:.2f} s")


def main():
    parser = argparse.ArgumentParser(description="Laptop Ethernet UDP Stock Data Streamer for Nexys A7 FPGA")
    parser.add_argument("--target-ip", type=str, default="192.168.1.50", help="Target FPGA IP address")
    parser.add_argument("--port", type=int, default=12345, help="Target UDP port (default: 12345)")
    parser.add_argument("--mode", type=str, choices=["mock", "file"], default="mock", help="Streaming mode (mock synthetic vs binary file)")
    parser.add_argument("--binfile", type=str, default="data/testing/processed/klines.bin", help="Path to binary stock data file")
    parser.add_argument("--delay", type=float, default=0.001, help="Inter-packet delay in seconds (default: 0.001s = 1ms)")
    parser.add_argument("--count", type=int, default=10000, help="Total mock packets to send (0 = infinite)")

    args = parser.parse_args()

    if args.mode == "mock":
        stream_mock_data(args.target-ip if hasattr(args, 'target-ip') else args.target_ip, args.port, args.delay, args.count)
    else:
        bin_path = Path(args.binfile)
        stream_binary_file(args.target_ip, args.port, bin_path, args.delay)


if __name__ == "__main__":
    main()
