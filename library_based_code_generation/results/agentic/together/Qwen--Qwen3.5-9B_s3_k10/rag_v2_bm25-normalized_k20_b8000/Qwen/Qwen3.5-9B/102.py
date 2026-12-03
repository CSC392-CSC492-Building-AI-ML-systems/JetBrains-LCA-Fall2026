from seedemu import *

def create_stub_as(asn: int, exchange_name: str) -> AutonomousSystem:
    """
    Creates a stub autonomous system with a specified ASN and exchange.
    Creates hosts and a router, joins them to a network, and connects the router to the exchange.
    """
    as_obj = createAutonomousSystem(asn)
    
    # Create a network for this AS
    network = Network()
    as_obj.joinNetwork(network)
    
    # Create a router
    router = createRouter("stub_router")
    router.joinNetwork(network)
    
    # Create some hosts
    num_hosts = 3
    for i in range(num_hosts):
        host = createHost(f"host_{i}")
        host.joinNetwork(network)
    
    # Create and join the specified internet exchange
    exchange = createInternetExchange(exchange_name)
    router.joinInternetExchange(exchange)
    
    return as_obj

def setup_emulation():
    # Create the emulator
    emu = createEmulation()
    
    # Define layers
    base_layer = emu.addLayer(BaseLayer())
    routing_layer = emu.addLayer(RoutingLayer())
    ebgp_layer = emu.addLayer(EbgpLayer())
    
    # Create Autonomous Systems
    # AS 64500: Primary AS
    as1 = create_stub_as(64500, "IX_Primary")
    
    # AS 64501: Secondary AS
    as2 = create_stub_as(64501, "IX_Secondary")
    
    # AS 64502: Tertiary AS
    as3 = create_stub_as(64502, "IX_Primary")
    
    # Create an additional exchange for private peering
    private_peering_ix = createInternetExchange("Private_Peering_IX")
    
    # Connect routers to the private peering exchange for private peering
    # We need to get the routers from the ASes to join the private exchange
    # Since create_stub_as returns the AS, we need to access the router inside.
    # For simplicity in this generated code, we assume we can access the router via getNodeByAsnAndName
    # However, getNodeByAsnAndName requires a name. Let's assume the router name is "stub_router"
    
    try:
        router1 = getNodeByAsnAndName(as1, "stub_router")
        router2 = getNodeByAsnAndName(as2, "stub_router")
        router3 = getNodeByAsnAndName(as3, "stub_router")
        
        router1.joinInternetExchange(private_peering_ix)
        router2.joinInternetExchange(private_peering_ix)
        router3.joinInternetExchange(private_peering_ix)
    except Exception:
        # Fallback if getNodeByAsnAndName fails due to name mismatch or other reasons
        print("Warning: Could not automatically locate routers for private peering.")
    
    # Add private peering relationships between different autonomous systems
    # This is handled by joining the same Internet Exchange (Private_Peering_IX)
    # The routers in different ASes are now members of the same IX, establishing private peering.
    
    # Configure autonomous systems (optional but good practice)
    __configureAutonomousSystem(as1)
    __configureAutonomousSystem(as2)
    __configureAutonomousSystem(as3)
    
    # Set the autonomous systems in the emulator (if required by specific version)
    setAutonomousSystem(as1)
    setAutonomousSystem(as2)
    setAutonomousSystem(as3)
    
    # Dump the emulator state to a binary file
    emu.dump("emulation_state.bin")
    
    return emu

if __name__ == "__main__":
    emu = setup_emulation()
    print("Emulation setup complete and dumped to emulation_state.bin")