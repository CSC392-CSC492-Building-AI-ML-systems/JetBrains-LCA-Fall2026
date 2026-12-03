from seed_emulator import *

# 1. Setup Base Emulator with Autonomous Systems and Hosts
# Using 10 stub ASs to accommodate the attacker, victims, and DNS infrastructure
base = makeEmulatorBaseWith10StubASAndHosts()

# 2. Create DNS Layer
# Create a dedicated AS for DNS infrastructure
dns_as = make_service_as("DNS-AS", 64512)
base.add_as(dns_as)

# Create Root Zone
root_zone = getRootZone()
root_server = createDirectory("root-server", root_zone, dns_as)
base.add_service(root_server)

# Create TLD Servers (e.g., .com)
tld_zone = Zone("com")
tld_server = createDirectory("tld-server", tld_zone, dns_as)
base.add_service(tld_server)

# Create ccTLD Servers (e.g., .us)
cc_tld_zone = Zone("us")
cc_tld_server = createDirectory("cc-tld-server", cc_tld_zone, dns_as)
base.add_service(cc_tld_server)

# Create Second-Level Zone Servers (e.g., example.com)
sl_zone = Zone("example.com")
sl_server = createDirectory("sl-zone-server", sl_zone, dns_as)
base.add_service(sl_server)

# Create Local DNS Server
local_dns_as = make_service_as("Local-DNS", 64513)
base.add_as(local_dns_as)
local_dns_server = createDirectory("local-dns", sl_zone, local_dns_as)
base.add_service(local_dns_server)

# Link zones appropriately
tld_zone.add_child(sl_zone)
sl_zone.add_child(root_zone) # Simplified hierarchy for demo

# 3. Create Ransomware Service
# Attacker AS
attacker_as = make_service_as("Ransomware-Attacker", 64514)
base.add_as(attacker_as)

# Create Ransomware Attacker
attacker = createDirectory("ransomware-attacker", "malware", attacker_as)
# Ensure attacker does not support botnet or Tor
attacker.set_supports_botnet(False)
attacker.set_supports_tor(False)
base.add_service(attacker)

# Victim AS
victim_as = make_service_as("Ransomware-Victims", 64515)
base.add_as(victim_as)

# Create 16 Ransomware Victims
victims = []
for i in range(16):
    victim_name = f"victim-{i}"
    victim = createDirectory(victim_name, "malware", victim_as)
    # Ensure victims do not support botnet
    victim.set_supports_botnet(False)
    # Victims do not explicitly need Tor disabled as per instruction, but typically they wouldn't run it
    victims.append(victim)
    base.add_service(victim)

# 4. Create Tor Service
tor_as = make_service_as("Tor-Network", 64516)
base.add_as(tor_as)

# Create Directory Authorities
da1 = createDirectory("da-1", "tor-da", tor_as)
da1.set_type("DirectoryAuthority")
base.add_service(da1)

da2 = createDirectory("da-2", "tor-da", tor_as)
da2.set_type("DirectoryAuthority")
base.add_service(da2)

# Create Relays
relay1 = createDirectory("relay-1", "tor-relay", tor_as)
relay1.set_type("Relay")
base.add_service(relay1)

relay2 = createDirectory("relay-2", "tor-relay", tor_as)
relay2.set_type("Relay")
base.add_service(relay2)

# Create Exit Node
exit_node = createDirectory("exit-node", "tor-exit", tor_as)
exit_node.set_type("Exit")
base.add_service(exit_node)

# Create Hidden Service linked to Ransomware Attacker
hidden_service = createDirectory("hidden-service", "tor-hidden", attacker_as)
hidden_service.set_type("HiddenService")
# Link the hidden service to the attacker
hidden_service.link_to(attacker)
base.add_service(hidden_service)

# 5. Compile the Emulator using Docker Compiler
# Define custom base images
attacker_image = DockerImage("custom-attacker", "alpine:latest")
victim_image = DockerImage("custom-victim", "alpine:latest")

# Configure Compiler
compiler = Compiler()
compiler.set_base_image(attacker_image)
compiler.set_base_image(victim_image)

# Copy necessary files (simulated paths)
compiler.copy_file("malware_config.json", "/etc/malware/")
compiler.copy_file("tor_config.conf", "/etc/tor/")

# Compile
output_dir = "emulator_output"
compiler.compile(output_dir)

# Make script executable
script_path = os.path.join(output_dir, "run_emulator.sh")
os.chmod(script_path, 0o755)

print(f"Emulator compiled successfully to {output_dir}")