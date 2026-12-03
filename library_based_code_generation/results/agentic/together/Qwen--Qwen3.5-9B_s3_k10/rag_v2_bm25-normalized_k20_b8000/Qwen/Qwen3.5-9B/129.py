import sys
import socket
import struct
import time
from scapy.all import IP, ICMPv6, sr1

def main():
    if len(sys.argv) != 3:
        print("Usage: python script.py <source_ip> <destination_ip>")
        sys.exit(1)

    source_ip = sys.argv[1]
    dest_ip = sys.argv[2]

    try:
        while True:
            # Create an ICMPv6 packet
            # ICMPv6 Echo Request type is 128, Echo Reply type is 129
            icmp = ICMPv6(type=128, code=0)
            
            # Construct the packet with source and destination IPs
            packet = IP(src=source_ip, dst=dest_ip)/icmp
            
            # Send the packet and wait for a reply
            start_time = time.time()
            reply = sr1(packet, timeout=1, verbose=False)
            end_time = time.time()
            
            if reply is not None:
                # Check if it's an Echo Reply (type 129)
                if reply.type == 129:
                    reply_time = end_time - start_time
                    print(f"Reply received from {reply.dst}")
                    print(f"Reply size: {len(reply)}")
                    print(f"Reply time: {reply_time:.4f} seconds")
                    # Extract sequence number if possible (stored in ICMP payload)
                    # ICMPv6 Echo Request/Reply payload format: 32-bit identifier, 32-bit sequence number
                    payload = bytes(reply[ICMPv6].payload)
                    if len(payload) >= 8:
                        sequence_number = struct.unpack("!I", payload[4:8])[0]
                        print(f"Echo sequence number: {sequence_number}")
                else:
                    print(f"Received unexpected ICMPv6 type: {reply.type}")
            else:
                print("No reply received.")
            
            # Small delay to avoid overwhelming the network
            time.sleep(0.1)

    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()