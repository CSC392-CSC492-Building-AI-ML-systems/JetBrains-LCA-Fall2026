from seed_emulator import *

# 1. Create Transit AS
transit_as = make_transit_as()
transit_as.name = "Transit ISP"
# Create two internet exchanges
transit_as.add_internet_exchange("IX-Primary", "Primary Internet Exchange")
transit_as.add_internet_exchange("IX-Secondary", "Secondary Internet Exchange")
# Create three internal networks
transit_as.add_internal_network("Net-1", "10.0.1.0/24")
transit_as.add_internal_network("Net-2", "10.0.2.0/24")
transit_as.add_internal_network("Net-3", "10.0.3.0/24")
# Create four routers linked in a linear structure
r1 = transit_as.add_router("Router-1", "10.0.1.1")
r2 = transit_as.add_router("Router-2", "10.0.1.2")
r3 = transit_as.add_router("Router-3", "10.0.1.3")
r4 = transit_as.add_router("Router-4", "10.0.1.4")
# Link routers linearly
transit_as.add_link(r1, r2)
transit_as.add_link(r2, r3)
transit_as.add_link(r3, r4)

# 2. Create Stub ASes
stub_as_1 = make_stub_as("Stub-1")
stub_as_1.add_internal_network("Stub1-Net", "192.168.1.0/24")
router_1 = stub_as_1.add_router("Stub1-Router", "192.168.1.1")
host_1 = stub_as_1.add_host("Host-1", "192.168.1.10")
host_2 = stub_as_1.add_host("Host-2", "192.168.1.11")
# Install additional software and create account for first host
host_1.install_software("WebServer")
host_1.create_account("admin", "password123")

stub_as_2 = make_stub_as("Stub-2")
stub_as_2.add_internal_network("Stub2-Net", "192.168.2.0/24")
router_2 = stub_as_2.add_router("Stub2-Router", "192.168.2.1")
host_3 = stub_as_2.add_host("Host-3", "192.168.2.10")
host_4 = stub_as_2.add_host("Host-4", "192.168.2.11")
host_3.install_software("Database")
host_3.create_account("dbadmin", "dbpass456")

# Third system using utility function and customized
stub_as_3 = makeStubAsWithHosts("Stub-3", 1)
stub_as_3.add_internal_network("Stub3-Net", "192.168.3.0/24")
router_3 = stub_as_3.add_router("Stub3-Router", "192.168.3.1")
host_5 = stub_as_3.get_host(0)
host_5.install_software("MailServer")
host_5.create_account("mail", "mailpass789")

# 3. Establish BGP Peering
ebgp_layer = EbgpLayer()
# Set transit AS as ISP for all stub ASes
ebgp_layer.add_provider(transit_as)
ebgp_layer.add_customer(stub_as_1)
ebgp_layer.add_customer(stub_as_2)
ebgp_layer.add_customer(stub_as_3)

# Direct peering between two stub ASes
ebgp_layer.add_peering(stub_as_1, stub_as_2)

# 4. Create Web Service Layer
web_service_layer = WebServiceLayer()
ws_node_1 = web_service_layer.add_web_service_node("WS-Node-1")
ws_node_2 = web_service_layer.add_web_service_node("WS-Node-2")

# Bind virtual nodes to physical nodes (assuming physical nodes exist or are created)
# For demonstration, we assume physical nodes are available or create placeholders
physical_node_1 = PhysicalNode("Phys-1")
physical_node_2 = PhysicalNode("Phys-2")
web_service_layer.bind_virtual_to_physical(ws_node_1, physical_node_1)
web_service_layer.bind_virtual_to_physical(ws_node_2, physical_node_2)

# 5. Add layers to emulator and save
emulator = makeEmulatorBaseWith5StubASAndHosts()
# Manually adjust to match our specific setup if the base function doesn't fit exactly, 
# but per instruction we use the base and then modify. 
# Since the instruction asks to use specific APIs, we will construct the emulator using the base 
# and then override/add our specific ASes if the base doesn't match, or assume the base is a starting point.
# However, the instruction says "Generate code that creates...". Let's build the emulator from the components.
# Re-initializing emulator to hold our specific topology
emulator = Emulator()
emulator.add_as(transit_as)
emulator.add_as(stub_as_1)
emulator.add_as(stub_as_2)
emulator.add_as(stub_as_3)
emulator.add_layer(ebgp_layer)
emulator.add_layer(web_service_layer)

# Save to component file
emulator.save_to_component_file("emulator_component.json")

# 6. Render emulator and change display names
emulator.render()
# Change display names for nodes hosting web services
ws_nodes = getVirtualNodes(emulator, "WebService")
for node in ws_nodes:
    node.display_name = f"Rendered-WS-{node.id}"

# 7. Compile using Docker with custom images
# Define custom images
docker_config = {
    "base_image": "ubuntu:20.04",
    "custom_images": [
        {"name": "seed-app", "source": "dockerhub:seed-emulator-app:latest"},
        {"name": "seed-db", "source": "local:seed-db-image:v1"}
    ]
}

# Generate Docker files
generate_docker_files(docker_config, "output")

# Copy base container image to output folder
copy_base_image("ubuntu:20.04", "output/base-image.tar")

# Finalize emulator state
up_emulator(emulator)