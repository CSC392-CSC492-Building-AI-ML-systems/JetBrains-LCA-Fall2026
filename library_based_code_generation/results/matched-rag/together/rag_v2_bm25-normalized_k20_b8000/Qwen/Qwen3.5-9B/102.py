from seedemu import *

def create_stub_as(asn: int, exchange_name: str) -> AutonomousSystem:
    """
    Creates a stub autonomous system with a specified ASN and exchange.
    Creates hosts and a router, joins them to a network, and connects the router to the exchange.
    """
    as_obj = createAutonomousSystem(asn)
    
    # Create a network for this AS
    net = Network()
    as_obj.joinNetwork(net)
    
    # Create a router
    router = createRouter("stub_router")
    router.joinNetwork(net)
    
    # Create some hosts
    num_hosts = 3
    for i in range(num_hosts):
        host = createHost(f"host_{i}")
        host.joinNetwork(net)
    
    # Create and join the internet exchange
    exchange = createInternetExchange(exchange_name)
    router.joinInternetExchange(exchange)
    
    return as_obj

def setup_private_peering(as1: AutonomousSystem, as2: AutonomousSystem):
    """
    Adds private peering relationships between two autonomous systems.
    """
    # Get the router from AS1 and AS2
    router1 = as1.getRouter()
    router2 = as2.getRouter()
    
    if router1 and router2:
        # Create a private peering link
        peering = PrivatePeering()
        router1.joinPeering(peering)
        router2.joinPeering(peering)

def main():
    # Create the emulator
    emu = createEmulation()
    
    # Define layers
    base_layer = emu.addLayer(BaseLayer())
    routing_layer = emu.addLayer(RoutingLayer())
    ebgp_layer = emu.addLayer(EbgpLayer())
    
    # Create Autonomous Systems
    # AS1: Stub AS with Exchange A
    asn1 = 65001
    exchange_a = "IX_A"
    as1 = create_stub_as(asn1, exchange_a)
    
    # AS2: Stub AS with Exchange A
    asn2 = 65002
    as2 = create_stub_as(asn2, exchange_a)
    
    # AS3: Stub AS with Exchange B
    asn3 = 65003
    exchange_b = "IX_B"
    as3 = create_stub_as(asn3, exchange_b)
    
    # AS4: Stub AS with Exchange B
    asn4 = 65004
    as4 = create_stub_as(asn4, exchange_b)
    
    # Add private peering between AS1 and AS2
    setup_private_peering(as1, as2)
    
    # Add private peering between AS3 and AS4
    setup_private_peering(as3, as4)
    
    # Add private peering between AS1 and AS3 (cross-exchange peering)
    setup_private_peering(as1, as3)
    
    # Configure autonomous systems (optional but good practice)
    __configureAutonomousSystem(as1)
    __configureAutonomousSystem(as2)
    __configureAutonomousSystem(as3)
    __configureAutonomousSystem(as4)
    
    # Set the autonomous systems in the emulator
    setAutonomousSystem(as1)
    setAutonomousSystem(as2)
    setAutonomousSystem(as3)
    setAutonomousSystem(as4)
    
    # Dump the emulator state to a binary file
    emu.dump("emulation_state.bin")
    
    print("Emulation setup complete and dumped to emulation_state.bin")

if __name__ == "__main__":
    main()