from bitcoinlib.encoding import *

# List of examples for base conversion
base_conversion_examples = [
    ((10, 16), 10, 16),
    ((255, 16), 16, 2),
    ((42, 10), 10, 36),
]

print("=== Base Conversion Examples ===")
for values, original_base, target_base in base_conversion_examples:
    print(f"Converting {values} from base {original_base} to base {target_base}: {change_base(values, original_base, target_base)}")

# List of Bitcoin addresses
bitcoin_addresses = [
    "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",
    "3J98t1WpEZ73CNmYviecrnyiWrnqRhWNLy",
    "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
]

print("\n=== Bitcoin Address to Public Key Hash ===")
for addr in bitcoin_addresses:
    try:
        pkh = addr_to_pubkeyhash(addr)
        print(f"Address: {addr} -> Public Key Hash: {pkh}")
    except Exception as e:
        print(f"Address: {addr} -> Error: {e}")

# List of public key hashes
public_key_hashes = [
    "751e76e8199196d454941c45d1b3a323f1433bd6",
    "a614f80356f65c6b5c1b3b3b3b3b3b3b3b3b3b3b"
]

print("\n=== Public Key Hash to Bitcoin Address ===")
for pkh in public_key_hashes:
    try:
        addr = pubkeyhash_to_addr(pkh)
        print(f"Public Key Hash: {pkh} -> Address: {addr}")
    except Exception as e:
        print(f"Public Key Hash: {pkh} -> Error: {e}")

# Redeem script example
redeem_script = "522103a34b99f22c790c4e36b2b3c2c35b098b63d3e1c6f8a2d4e5f6a7b8c9d0e1f2a32103b45c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b52103c56d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b565ae"

print("\n=== Redeem Script to Public Key Hash ===")
try:
    pkh_from_script = hash160(redeem_script)
    pkh_hex = to_bytes(pkh_from_script).hex()
    print(f"Redeem Script: {redeem_script[:20]}... -> Public Key Hash: {pkh_hex}")
except Exception as e:
    print(f"Redeem Script: {redeem_script[:20]}... -> Error: {e}")

# DER encoded signature example
der_signature = "3045022100f3581e1972f8045f3d808ee49180fb7382297f0e47d2e53bbe72f58be68b545e0220528d047e57e666e11c23475f659a84e3b9f1e3d5c6a7b8c9d0e1f2a3b4c5d6e7"

print("\n=== DER Signature Conversion ===")
try:
    converted_sig = convert_der_sig(der_signature)
    print(f"DER Signature: {der_signature[:20]}... -> Converted: {converted_sig}")
except Exception as e:
    print(f"DER Signature: {der_signature[:20]}... -> Error: {e}")

# Integer to VarByteInt conversion
integer_value = 123456789
print("\n=== Integer to VarByteInt Conversion ===")
try:
    varbyte_int = int_to_varbyteint(integer_value)
    back_to_int = varbyteint_to_int(varbyte_int)
    print(f"Integer: {integer_value} -> VarByteInt: {varbyte_int} -> Back to Integer: {back_to_int}")
except Exception as e:
    print(f"Integer: {integer_value} -> Error: {e}")

# Data normalization
data_list = ["  hello  ", "world", "  test  ", "data"]
print("\n=== Data Normalization ===")
try:
    normalized_strings = [normalize_string(s) for s in data_list]
    normalized_vars = [normalize_var(s) for s in data_list]
    print(f"Original: {data_list}")
    print(f"Normalized Strings: {normalized_strings}")
    print(f"Normalized Vars: {normalized_vars}")
except Exception as e:
    print(f"Data Normalization -> Error: {e}")

# Bech32 address conversion
bech32_address = "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
print("\n=== Bech32 Address Conversion ===")
try:
    pkh_from_bech32 = addr_bech32_to_pubkeyhash(bech32_address)
    bech32_from_pkh = pubkeyhash_to_addr_bech32(pkh_from_bech32)
    print(f"Bech32 Address: {bech32_address} -> Public Key Hash: {pkh_from_bech32} -> Bech32 Address: {bech32_from_pkh}")
except Exception as e:
    print(f"Bech32 Address: {bech32_address} -> Error: {e}")