from seed_emulator import (
    makeEmulatorBaseWith5StubASAndHosts,
    createInternetExchange,
    createAutonomousSystem,
    BgpAttackerComponent,
    BgpAttackerInjectorHook,
    joinInternetExchange,
    joinNetwork,
    getInternetExchanges,
    setInternetExchange,
    shouldMerge,
    createEmulation,
    Emulator
)
import os

def create_stub_as_with_web_server_and_router(asn: int, name: str, network_name: str, iex_name: str):
    as_obj = createAutonomousSystem(asn, name)
    web_server = PoAServer(asn, "web-server", 8080)
    router = Router(asn, "router")
    as_obj.add_node(web_server)
    as_obj.add_node(router)
    network = createNetwork(network_name)
    iex = getInternetExchanges()[iex_name]
    as_obj.joinNetwork(network)
    as_obj.joinInternetExchange(iex)
    return as_obj

def setup_networks_and_exchanges():
    iex1 = createInternetExchange("iex1")
    iex2 = createInternetExchange("iex2")
    iex3 = createInternetExchange("iex3")
    networks = [
        createNetwork("net1"),
        createNetwork("net2"),
        createNetwork("net3")
    ]
    return [iex1, iex2, iex3], networks

def setup_private_peerings(as_list):
    for i in range(len(as_list) - 1):
        as1 = as_list[i]
        as2 = as_list[i + 1]
        as1.add_private_peering(as2)
        as2.add_private_peering(as1)

def add_bgp_attacker(iex_name: str, target_prefixes: list):
    attacker = BgpAttackerComponent("attacker", target_prefixes)
    iex = getInternetExchanges()[iex_name]
    attacker.joinInternetExchange(iex)
    return attacker

def main():
    os.makedirs("emulation_output", exist_ok=True)
    iexs, networks = setup_networks_and_exchanges()
    base_emulator = makeEmulatorBaseWith5StubASAndHosts()
    stub_as_list = []
    for iex in iexs:
        for j in range(2):
            asn = 65000 + i * 10 + j
            name = f"stub_{iex.name}_{j}"
            net_name = f"net_{iex.name}"
            stub_as = create_stub_as_with_web_server_and_router(asn, name, net_name, iex.name)
            stub_as_list.append(stub_as)
    as1 = createAutonomousSystem(65100, "AS1")
    as2 = createAutonomousSystem(65200, "AS2")
    as1.joinNetwork(networks[0])
    as1.joinInternetExchange(iexs[0])
    as2.joinNetwork(networks[1])
    as2.joinInternetExchange(iexs[1])
    stub_as_list.extend([as1, as2])
    setup_private_peerings(stub_as_list)
    attacker = add_bgp_attacker("iex1", ["192.168.1.0/24"])
    hook = BgpAttackerInjectorHook(attacker)
    merged_emulator = shouldMerge(base_emulator, hook)
    emulation = createEmulation(merged_emulator)
    emulation.compile_to_docker("emulation_output")
    print("Emulation compiled successfully to emulation_output/")

if __name__ == "__main__":
    main()