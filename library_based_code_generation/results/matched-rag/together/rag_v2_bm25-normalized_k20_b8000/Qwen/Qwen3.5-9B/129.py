import sys
import socket
import struct
import time
from scapy.all import *

def main():
    if len(sys.argv) != 3:
        print("Usage: python icmp6_ping.py <source_ip> <destination_ip>")
        sys.exit(1)

    source_ip = sys.argv[1]
    dest_ip = sys.argv[2]

    try:
        while True:
            # Create an ICMPv6 Echo Request packet
            pkt = IP(src=source_ip, dst=dest_ip)/ICMPv6EchoRequest()
            
            # Send the packet
            print(f"Sending ICMPv6 Echo Request to {dest_ip}...")
            response, unanswered = sr(pkt, timeout=2)
            
            if response:
                reply = response[0]
                # Decode the reply
                if reply.haslayer(ICMPv6EchoReply):
                    echo_reply = reply[ICMPv6EchoReply]
                    seq_num = echo_reply.seq
                    dest_addr = reply[IP].dst
                    
                    print(f"Received Echo Reply!")
                    print(f"Reply Size: {len(reply)}")
                    print(f"Destination IP: {dest_addr}")
                    print(f"Echo Sequence Number: {seq_num}")
                else:
                    print(f"Received unexpected reply type: {reply.summary()}")
            else:
                print(f"No reply received from {dest_ip}")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nPing stopped by user.")
        sys.exit(0)

if __name__ == "__main__":
    main()