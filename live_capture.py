"""
================================================================================
Live Network Packet Capture & Real-Time N-BaIoT Feature Extractor
================================================================================

NOTE / DISCLAIMER:
This script provides a simplified real-time approximation of the N-BaIoT
statistical features (true N-BaIoT computes exponentially-decayed streaming
statistics per host and host-pair; this implementation uses windowed counts
and jitter over recent packet history as a practical proxy suitable for a
live demo and real-time inference pipeline).
================================================================================
"""

import os
import sys
import json
import time
from datetime import datetime
from collections import deque
from scapy.all import sniff, IP, get_if_list, conf
from scapy.arch.windows import get_windows_if_list


# ----------------------------------------------------------------------
# 1. Load Reduced Feature List (15 Features)
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURE_LIST_PATH = os.path.join(SCRIPT_DIR, "processed", "reduced_feature_list.json")

def load_feature_list(filepath=FEATURE_LIST_PATH):
    """Loads the ordered list of 15 feature names from JSON."""
    if not os.path.exists(filepath):
        # Fallback to current working directory if relative path fails
        alt_path = os.path.join("processed", "reduced_feature_list.json")
        if os.path.exists(alt_path):
            filepath = alt_path
        else:
            raise FileNotFoundError(f"Could not locate feature list at: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    return feature_names


# ----------------------------------------------------------------------
# 2. List & Inspect Network Interfaces (with Wi-Fi detection)
# ----------------------------------------------------------------------
def list_wifi_interfaces():
    """
    Combines Scapy's get_if_list() and get_windows_if_list() to list all
    available interfaces with friendly names, IPs, MAC addresses, and
    highlights Wireless / Wi-Fi adapters.
    
    Returns:
        List of dicts representing each interface and its Scapy identifier.
    """
    scapy_ifaces = get_if_list()
    windows_ifaces = get_windows_if_list()

    print("\n" + "=" * 80)
    print("                    AVAILABLE NETWORK INTERFACES")
    print("=" * 80)

    # Build mapping by GUID
    win_map_by_guid = {}
    for win_if in windows_ifaces:
        guid = win_if.get("guid", "").strip("{}").lower()
        if guid:
            win_map_by_guid[guid] = win_if

    parsed_interfaces = []
    
    # Iterate through windows interfaces
    for idx, win_if in enumerate(windows_ifaces, start=1):
        name = win_if.get("name", "Unknown")
        desc = win_if.get("description", "")
        ips = [ip for ip in win_if.get("ips", []) if ":" not in ip]  # IPv4 only
        ip_str = ", ".join(ips) if ips else "No IPv4"
        mac = win_if.get("mac", "N/A")
        guid = win_if.get("guid", "")

        # Determine if it is a wireless interface
        desc_lower = desc.lower()
        name_lower = name.lower()
        is_wifi = ("wi-fi" in desc_lower or "wifi" in desc_lower or "wireless" in desc_lower or
                   "wi-fi" in name_lower or "wifi" in name_lower or "wireless" in name_lower or
                   "802.11" in desc_lower)

        # Match with Scapy device string
        matched_scapy_dev = None
        for dev in scapy_ifaces:
            if guid and guid.lower() in dev.lower():
                matched_scapy_dev = dev
                break

        # Fallback to win_if name or guid device
        scapy_id = matched_scapy_dev if matched_scapy_dev else (f"\\Device\\NPF_{guid}" if guid else name)

        if_entry = {
            "index": idx,
            "name": name,
            "desc": desc,
            "ipv4": ip_str,
            "mac": mac,
            "guid": guid,
            "is_wifi": is_wifi,
            "scapy_id": scapy_id
        }
        parsed_interfaces.append(if_entry)

        wifi_badge = " [★ WIRELESS / WI-FI]" if is_wifi else ""
        print(f"[{idx:2d}] {name}{wifi_badge}")
        print(f"     Description: {desc}")
        print(f"     IPv4:        {ip_str}")
        print(f"     MAC:         {mac}")
        print(f"     Device ID:   {scapy_id}")
        print("-" * 80)

    return parsed_interfaces


# ----------------------------------------------------------------------
# 3. Rolling Feature Window Tracker (Proxy for N-BaIoT Features)
# ----------------------------------------------------------------------
class FeatureWindowTracker:
    """
    Maintains a rolling buffer of packet timestamps and sizes for a given target host.
    Computes windowed statistics matching the 15 reduced N-BaIoT features across
    time windows: 0.01s, 0.1s, 1s, 3s, and 5s.
    """
    WINDOW_MAP = {
        "0.01": 0.01,
        "0.1": 0.1,
        "1": 1.0,
        "3": 3.0,
        "5": 5.0
    }

    def __init__(self, host_ip, feature_names, max_packets=2000):
        self.host_ip = host_ip
        self.feature_names = feature_names
        self.max_packets = max_packets
        # Store tuples: (timestamp, size, direction)
        self.packets = deque(maxlen=max_packets)

    def add_packet(self, timestamp, size, direction):
        """
        Record an incoming or outgoing packet.
        
        Args:
            timestamp (float): UNIX epoch timestamp of packet arrival.
            size (int): Total packet length in bytes.
            direction (str): 'out' (src == host_ip) or 'in' (dst == host_ip).
        """
        self.packets.append({
            "time": float(timestamp),
            "size": int(size),
            "direction": direction
        })

    def compute_features(self, reference_time=None):
        """
        Computes the ordered dictionary of 15 features based on the rolling window.
        
        Features include:
        - Weight (*_weight): Packet count in window (proxy for decayed packet count)
        - Jitter (*_jit_mean): Mean inter-arrival time in milliseconds between
                               consecutive packets in window
        """
        if reference_time is None:
            reference_time = time.time() if not self.packets else self.packets[-1]["time"]

        features_dict = {}

        # Precompute packet subsets for each window
        window_packets = {}
        for win_label, win_sec in self.WINDOW_MAP.items():
            cutoff = reference_time - win_sec
            pkts = [p for p in self.packets if p["time"] >= cutoff]
            window_packets[win_label] = pkts

        # Compute for each feature name in the exact ordered list
        for feat in self.feature_names:
            # Detect window label in feature name
            win_label = None
            for w in ["0.01", "0.1", "5", "3", "1"]:  # match longer strings first
                if f"L{w}" in feat:
                    win_label = w
                    break

            if win_label is None:
                features_dict[feat] = 0.0
                continue

            pkts = window_packets.get(win_label, [])

            if "weight" in feat:
                # Packet count within window as proxy for weight
                features_dict[feat] = float(len(pkts))

            elif "jit" in feat or "mean" in feat:
                # Inter-arrival jitter mean in milliseconds
                if len(pkts) >= 2:
                    diffs = [
                        (pkts[i]["time"] - pkts[i - 1]["time"]) * 1000.0
                        for i in range(1, len(pkts))
                    ]
                    # Filter out negative time drifts if any
                    valid_diffs = [d for d in diffs if d >= 0]
                    features_dict[feat] = float(sum(valid_diffs) / len(valid_diffs)) if valid_diffs else 0.0
                else:
                    features_dict[feat] = 0.0

            else:
                # Default fallback
                features_dict[feat] = float(len(pkts))

        return features_dict


# ----------------------------------------------------------------------
# 4. Main Capture and Periodic Inspection Loop
# ----------------------------------------------------------------------
def main():
    print("=" * 80)
    print("      IoT Real-Time Feature Extractor & Live Traffic Sniffer")
    print("=" * 80)

    # 1. Load Feature Names
    try:
        feature_names = load_feature_list()
        print(f"[✓] Loaded {len(feature_names)} features from {FEATURE_LIST_PATH}")
    except Exception as e:
        print(f"[!] Error loading feature list: {e}")
        sys.exit(1)

    # 2. Prompt for ESP32 IP
    target_ip = input("\nEnter Target ESP32 IP address (e.g. 192.168.1.50): ").strip()
    while not target_ip:
        target_ip = input("Target IP cannot be empty. Please enter ESP32 IP: ").strip()

    # 3. List Interfaces and Prompt for Interface Number
    interfaces = list_wifi_interfaces()
    if not interfaces:
        print("[!] No network interfaces found. Ensure Npcap is installed.")
        sys.exit(1)

    while True:
        choice = input(f"\nEnter Interface Number to sniff on [1-{len(interfaces)}]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(interfaces):
            selected_iface_info = interfaces[int(choice) - 1]
            break
        print(f"[!] Invalid selection. Please enter a number between 1 and {len(interfaces)}.")

    selected_iface = selected_iface_info["scapy_id"]
    iface_name = selected_iface_info["name"]

    print("\n" + "=" * 80)
    print(f"[*] Starting Packet Capture:")
    print(f"    - Target ESP32 IP: {target_ip}")
    print(f"    - Selected Interface: [{selected_iface_info['index']}] {iface_name}")
    print(f"    - Scapy Device: {selected_iface}")
    print(f"    - Report Interval: Every 2.0 seconds")
    print(f"    - Press Ctrl+C to stop capture")
    print("=" * 80 + "\n")

    tracker = FeatureWindowTracker(host_ip=target_ip, feature_names=feature_names, max_packets=2000)
    state = {
        "last_report_time": time.time(),
        "total_packets": 0,
        "esp32_packets": 0
    }

    def packet_callback(pkt):
        current_time = time.time()
        state["total_packets"] += 1

        if IP in pkt:
            src_ip = pkt[IP].src
            dst_ip = pkt[IP].dst

            if src_ip == target_ip or dst_ip == target_ip:
                state["esp32_packets"] += 1
                pkt_time = float(pkt.time) if hasattr(pkt, "time") and pkt.time else current_time
                pkt_len = len(pkt)
                direction = "out" if src_ip == target_ip else "in"

                tracker.add_packet(timestamp=pkt_time, size=pkt_len, direction=direction)

        # Check periodic report timer (every 2.0 seconds)
        if current_time - state["last_report_time"] >= 2.0:
            state["last_report_time"] = current_time
            features = tracker.compute_features(reference_time=current_time)

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[⏱ {now_str}] Captured ESP32 Packets: {state['esp32_packets']} (Total Sniffed: {state['total_packets']})")
            print("-" * 80)
            print(f"{'Feature Name':<25} | {'Computed Value':>15}")
            print("-" * 80)
            for feat_name, val in features.items():
                print(f"{feat_name:<25} | {val:>15.4f}")
            print("-" * 80)

    # Run Scapy Sniffer
    try:
        # BPF filter helps reduce packet overhead at kernel/Npcap driver level
        bpf_filter = f"ip host {target_ip}"
        try:
            sniff(iface=selected_iface, filter=bpf_filter, prn=packet_callback, store=False)
        except Exception as bpf_err:
            # Fallback without BPF filter if driver doesn't support the filter on this adapter
            print(f"[!] BPF filter note: {bpf_err}. Running in promiscuous mode with Scapy Python filtering...")
            sniff(iface=selected_iface, prn=packet_callback, store=False)

    except KeyboardInterrupt:
        print("\n\n[✓] Capture stopped by user. Summary:")
        print(f"    - Total packets processed: {state['total_packets']}")
        print(f"    - ESP32 packets tracked:    {state['esp32_packets']}")
        print("[✓] Done.")
    except Exception as e:
        print(f"\n[!] Sniffing error: {e}")
        print("Note: On Windows, packet sniffing requires running the command prompt or terminal as Administrator.")


if __name__ == "__main__":
    main()
