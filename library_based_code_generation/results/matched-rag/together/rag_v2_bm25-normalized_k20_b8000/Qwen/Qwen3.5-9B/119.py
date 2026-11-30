from seed_emulator import *

def create_ransomware_service():
    # Create Autonomous System for Attacker
    attacker_as = make_service_as("AttackerAS", 64512)
    attacker_host = attacker_as.add_host("attacker_host")
    
    # Create Ransomware Attacker
    ransomware_attacker = _createService("RansomwareAttacker", attacker_host)
    ransomware_attacker.install_on_host(attacker_host)
    
    # Create 16 Victims in different ASes
    victims = []
    for i in range(16):
        victim_as = make_service_as(f"VictimAS_{i}", 64513 + i)
        victim_host = victim_as.add_host(f"victim_host_{i}")
        ransomware_victim = _createService("RansomwareVictim", victim_host)
        ransomware_victim.install_on_host(victim_host)
        victims.append(ransomware_victim)
    
    return ransomware_attacker, victims

def create_tor_service(attacker_host):
    # Create Tor Service
    tor_service = TorService()
    
    # Create Directory Authorities
    da_hosts = []
    for i in range(3):
        da_as = make_service_as(f"DA_AS_{i}", 64520 + i)
        da_host = da_as.add_host(f"da_host_{i}")
        da = _createService("DirectoryAuthority", da_host)
        da.install_on_host(da_host)
        da_hosts.append(da)
    
    # Create Relays
    relay_hosts = []
    for i in range(5):
        relay_as = make_service_as(f"Relay_AS_{i}", 64525 + i)
        relay_host = relay_as.add_host(f"relay_host_{i}")
        relay = _createService("TorRelay", relay_host)
        relay.install_on_host(relay_host)
        relay_hosts.append(relay)
    
    # Create Exit Nodes
    exit_hosts = []
    for i in range(3):
        exit_as = make_service_as(f"Exit_AS_{i}", 64530 + i)
        exit_host = exit_as.add_host(f"exit_host_{i}")
        exit_node = _createService("TorExit", exit_host)
        exit_node.install_on_host(exit_host)
        exit_hosts.append(exit_node)
    
    # Create Hidden Service linked to attacker
    hidden_service_as = make_service_as("HiddenServiceAS", 64535)
    hidden_service_host = hidden_service_as.add_host("hidden_service_host")
    hidden_service = _createService("HiddenService", hidden_service_host)
    hidden_service.install_on_host(hidden_service_host)
    hidden_service.link_to(attacker_host)
    
    return tor_service, da_hosts, relay_hosts, exit_hosts, hidden_service

def create_dns_layer():
    # Create Root Server
    root_as = make_service_as("RootAS", 64540)
    root_server = _createService("RootServer", root_as.add_host("root_server"))
    root_server.install_on_host(root_as.add_host("root_server"))
    
    # Create TLD Servers
    tld_servers = []
    for tld in ["com", "org", "net"]:
        tld_as = make_service_as(f"TLD_AS_{tld}", 64541)
        tld_server = _createService("TLDServer", tld_as.add_host(f"tld_server_{tld}"))
        tld_server.install_on_host(tld_as.add_host(f"tld_server_{tld}"))
        tld_servers.append(tld_server)
    
    # Create ccTLD Servers
    ccTLD_servers = []
    for ccTLD in ["us", "uk", "de"]:
        ccTLD_as = make_service_as(f"ccTLD_AS_{ccTLD}", 64542)
        ccTLD_server = _createService("ccTLDServer", ccTLD_as.add_host(f"ccTLD_server_{ccTLD}"))
        ccTLD_server.install_on_host(ccTLD_as.add_host(f"ccTLD_server_{ccTLD}"))
        ccTLD_servers.append(ccTLD_server)
    
    # Create Second-Level Zone Servers
    zone_servers = []
    for zone in ["example.com", "test.org"]:
        zone_as = make_service_as(f"Zone_AS_{zone}", 64543)
        zone_server = _createService("ZoneServer", zone_as.add_host(f"zone_server_{zone}"))
        zone_server.install_on_host(zone_as.add_host(f"zone_server_{zone}"))
        zone_servers.append(zone_server)
    
    # Create Local DNS Server
    local_dns_as = make_service_as("LocalDNSAS", 64544)
    local_dns_server = _createService("LocalDNS", local_dns_as.add_host("local_dns_server"))
    local_dns_server.install_on_host(local_dns_as.add_host("local_dns_server"))
    
    return root_server, tld_servers, ccTLD_servers, zone_servers, local_dns_server

def compile_emulator(ransomware_attacker, victims, tor_service, dns_layer, output_dir):
    # Create base images
    attacker_image = makeEmulatorBaseWith5StubASAndHosts("attacker_base")
    victim_image = makeEmulatorBaseWith10StubASAndHosts("victim_base")
    
    # Copy necessary files
    import shutil
    import os
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    
    # Compile and package
    emulator_config = {
        "attacker_image": attacker_image,
        "victim_image": victim_image,
        "services": {
            "ransomware": ransomware_attacker,
            "victims": victims,
            "tor": tor_service,
            "dns": dns_layer
        }
    }
    
    # Save configuration
    config_path = os.path.join(output_dir, "emulator_config.json")
    with open(config_path, 'w') as f:
        import json
        json.dump(emulator_config, f)
    
    # Make script executable
    script_path = os.path.join(output_dir, "run_emulator.sh")
    with open(script_path, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(f"docker-compose -f {output_dir}/docker-compose.yml up -d\n")
    os.chmod(script_path, 0o755)
    
    return output_dir

# Main execution
if __name__ == "__main__":
    output_directory = "./emulator_output"
    
    # Create services
    ransomware_attacker, victims = create_ransomware_service()
    tor_service, da_hosts, relay_hosts, exit_hosts, hidden_service = create_tor_service(ransomware_attacker.host)
    root_server, tld_servers, ccTLD_servers, zone_servers, local_dns_server = create_dns_layer()
    
    # Compile emulator
    compile_emulator(ransomware_attacker, victims, tor_service, {
        "root": root_server,
        "tlds": tld_servers,
        "ccTLDs": ccTLD_servers,
        "zones": zone_servers,
        "local": local_dns_server
    }, output_directory)
    
    print(f"Emulator compiled successfully in {output_directory}")