from seedemu import *

# Initialize the emulator
emulator = makeEmulatorBaseWith5StubASAndHosts()

# Create Internet Exchange
ix = createInternetExchange("IX-001")
ix.displayName = "Primary Internet Exchange"
ix.description = "Main IX for peering"
setInternetExchange(emulator, ix)

# Create three Autonomous Systems
as_list = []
for i in range(3):
    asn = 64512 + i
    as_obj = createAutonomousSystem(asn)
    as_obj.displayName = f"AS-{asn}"
    as_obj.description = f"Autonomous System {asn}"
    
    # Create network
    net = Network(f"Net-{asn}")
    net.displayName = f"Network for AS-{asn}"
    net.description = f"Primary network for AS-{asn}"
    as_obj.addNetwork(net)
    
    # Create router joining two networks (if multiple nets exist, otherwise self-loop for demo)
    if i == 0:
        net2 = Network(f"Net2-{asn}")
        net2.displayName = f"Secondary Network for AS-{asn}"
        net2.description = f"Secondary network for AS-{asn}"
        as_obj.addNetwork(net2)
        router = Router("Rtr-0")
        router.displayName = f"Router 0 for AS-{asn}"
        router.description = f"Core router for AS-{asn}"
        router.join(net)
        router.join(net2)
        as_obj.addRouter(router)
    else:
        router = Router("Rtr-0")
        router.displayName = f"Router 0 for AS-{asn}"
        router.description = f"Core router for AS-{asn}"
        router.join(net)
        as_obj.addRouter(router)
    
    # Create host joining a network
    host = Host("Host-0")
    host.displayName = f"Host 0 for AS-{asn}"
    host.description = f"End host for AS-{asn}"
    host.join(net)
    as_obj.addHost(host)
    
    # Install web service on virtual node and bind to host
    vNode = VirtualNode("WebNode")
    vNode.displayName = f"Web Node for AS-{asn}"
    vNode.description = f"Web service node for AS-{asn}"
    vNode.install(PoAServer())
    vNode.bindTo(host)
    as_obj.addVirtualNode(vNode)
    
    as_obj.__configureAutonomousSystem()
    as_list.append(as_obj)

# Peer ASes with Internet Exchange
for as_obj in as_list:
    as_obj.joinInternetExchange(ix)

# Add all layers to emulator
for as_obj in as_list:
    emulator.addAutonomousSystem(as_obj)

# Render and compile
emulator.render()
emulator.compileDocker(enableInternetMap=True)