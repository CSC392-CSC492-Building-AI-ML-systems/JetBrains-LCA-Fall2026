from bitcoinlib.encoding import *

# List of examples for base conversion
base_conversion_examples = [
    ((10, 16), 10, 16),
    ((255, 16), 16, 2),
    ((42, 10), 10, 36),
]

print("=== Base Conversion Examples ===")
for values, original_base, target_base in base_conversion_examples:
    print(f"Example: {values} (base {original_base}) -> base {target_base}")
    result = change_base(values, original_base, target_base)
    print(f"Result: {result}\n")

# List of Bitcoin addresses
bitcoin_addresses = [
    "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",
    "3J98t1WpEZ73CNmYviecrnyiWrnqRhWNLy",
    "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
]

print("=== Bitcoin Address to Public Key Hash ===")
for addr in bitcoin_addresses:
    print(f"Address: {addr}")
    try:
        pkh = addr_to_pubkeyhash(addr)
        print(f"Public Key Hash: {pkh}\n")
    except Exception as e:
        print(f"Error converting {addr}: {e}\n")

# Conversion from public key hashes to Bitcoin addresses
public_key_hashes = [
    "751e76e8199196d454941c45d1b3a323f1433bd6",
    "a614f80356f65c7a7eb77af2dcbe6f73abbd6a6e"
]

print("=== Public Key Hash to Bitcoin Address ===")
for pkh in public_key_hashes:
    print(f"Public Key Hash: {pkh}")
    try:
        addr = pubkeyhash_to_addr(pkh)
        print(f"Bitcoin Address: {addr}\n")
    except Exception as e:
        print(f"Error converting {pkh}: {e}\n")

# Creation of a public key hash from a redeem script
redeem_script = "522103ab6802957132d0951a318d6e9b44ju4u4u4u4u4u4u4u4u4u4u4u4u4u4u4u4u4u52ae"
print("=== Public Key Hash from Redeem Script ===")
try:
    pkh_bytes = hash160(redeem_script)
    pkh_hex = pkh_bytes.to_bytes()
    print(f"Redeem Script: {redeem_script}")
    print(f"Public Key Hash (Hex): {pkh_hex.hex()}\n")
except Exception as e:
    print(f"Error processing redeem script: {e}\n")

# Conversion of a DER encoded signature
der_signature = "3045022100f3581e1972f80c9552252b524f76c2d9e05ef8d4324ec84d341f7f07f9d34f4002202845171461c2f0bb01b8b50830f38e3d6e78ca93e0059d1a85c0d2c4e1c0c0c0"
print("=== DER Signature Conversion ===")
try:
    converted_sig = convert_der_sig(der_signature)
    print(f"Original DER Signature: {der_signature}")
    print(f"Converted Signature: {converted_sig}\n")
except Exception as e:
    print(f"Error converting DER signature: {e}\n")

# Conversion of an integer to a varbyte integer and back
integer_value = 123456789
print("=== Integer to Varbyte Integer Conversion ===")
try:
    varbyte = int_to_varbyteint(integer_value)
    recovered_int = varbyteint_to_int(varbyte)
    print(f"Original Integer: {integer_value}")
    print(f"Varbyte Representation: {varbyte}")
    print(f"Recovered Integer: {recovered_int}\n")
except Exception as e:
    print(f"Error converting integer: {e}\n")

# Normalization of data
data_list = ["  hello  ", "world\t", "test\n"]
print("=== Data Normalization ===")
try:
    normalized_strings = [normalize_string(d) for d in data_list]
    normalized_vars = [normalize_var(d) for d in data_list]
    print(f"Original Data: {data_list}")
    print(f"Normalized Strings: {normalized_strings}")
    print(f"Normalized Vars: {normalized_vars}\n")
except Exception as e:
    print(f"Error normalizing data: {e}\n")

# Bech32 address conversions
bech32_address = "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
print("=== Bech32 Address Conversions ===")
try:
    pkh_from_bech32 = addr_bech32_to_pubkeyhash(bech32_address)
    bech32_from_pkh = pubkeyhash_to_addr_bech32(pkh_from_bech32)
    print(f"Bech32 Address: {bech32_address}")
    print(f"Public Key Hash: {pkh_from_bech32}")
    print(f"Converted Back to Bech32: {bech32_from_pkh}\n")
except Exception as e:
    print(f"Error converting Bech32 address: {e}\n")