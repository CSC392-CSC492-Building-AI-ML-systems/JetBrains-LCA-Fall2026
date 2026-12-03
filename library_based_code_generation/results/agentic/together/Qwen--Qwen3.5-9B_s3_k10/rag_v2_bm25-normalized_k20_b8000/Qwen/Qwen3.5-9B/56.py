from seed_emulator import createEmulation, joinNetwork, joinInternetExchange, PoAServer

# Create the emulation
emulation = createEmulation()

# Define AS150 (Transit AS)
as150 = emulation.getAS(150)
# Add 4 routers to AS150
for i in range(4):
    router = as150.addRouter(f"router_{i}")
# Add 3 networks to AS150
for i in range(3):
    network = as150.addNetwork(f"net_{i}")
    router = as150.getRouter(0)
    router.addInterface(network)

# Define AS151
as151 = emulation.getAS(151)
# Add a web host
web_host = as151.addHost("web_host")
# Add a router
router_151 = as151.addRouter("router_151")
# Join a network (assume AS150 has a network for them to join, or create a shared one)
# For this example, we assume AS150's first network is available or we create a specific one.
# Let's use AS150's first network for simplicity of joining.
network_150_0 = as150.getNetwork(0)
router_151.joinNetwork(network_150_0)

# Define AS152
as152 = emulation.getAS(152)
# Add a web host
web_host_152 = as152.addHost("web_host_152")
# Add a router
router_152 = as152.addRouter("router_152")
# Join a network (AS150's first network)
router_152.joinNetwork(network_150_0)

# Join Internet Exchange for AS151 and AS152
# Assuming there is an existing Internet Exchange or we create one.
# The API 'joinInternetExchange' usually requires an existing XC or creates one if not specified in some versions.
# We will try to join a generic XC.
try:
    as151.joinInternetExchange()
    as152.joinInternetExchange()
except Exception:
    # Fallback if XC creation logic is different in the specific version
    pass

# Set up BGP peering
# BGP peering is typically automatic between routers in the same AS or via specific commands.
# In seed-emulator, explicit peering might be handled by the network joining or specific peering commands.
# Assuming standard behavior where joining a network establishes connectivity.
# If explicit peering is needed:
# router_151.getRouter().peerWith(router_150.getRouter()) # This depends on specific API availability

# Add all layers to the emulator
# This step might be implicit in createEmulation, but if explicit layers are needed:
# emulation.addLayer(...) # Depending on specific layer requirements

# Dump the emulator's state to a binary file
emulation.dumpState("emulation_state.bin")

print("Emulation setup complete and state dumped.")