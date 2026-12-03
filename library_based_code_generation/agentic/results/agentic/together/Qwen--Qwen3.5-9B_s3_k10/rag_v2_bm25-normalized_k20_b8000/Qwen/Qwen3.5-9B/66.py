from hpeOneView import OneViewClient
import os

def main():
    # Establish connection using configuration file
    config_file = os.path.join(os.path.dirname(__file__), 'oneview_config.json')
    client = OneViewClient(config_file=config_file)

    # Create a scope
    scope = client.scopes.create(name="NewScope", description="Test Scope")
    print(f"Created Scope: {scope.name}")

    # Create a user with specific permissions
    user = client.users.create(name="admin_user", password="SecurePass123!", roles=["Administrator"])
    print(f"Created User: {user.name}")

    # Create multiple users with different permissions
    users = client.users.create_multiple([
        {"name": "user1", "password": "Pass1!", "roles": ["Reader"]},
        {"name": "user2", "password": "Pass2!", "roles": ["Writer"]},
        {"name": "user3", "password": "Pass3!", "roles": ["Administrator", "Reader"]}
    ])
    print(f"Created {len(users)} users.")

    # Update user password
    updated_user = client.users.update_password(user.name, "NewSecurePass456!")
    print(f"Updated password for {updated_user.name}")

    # Add a new role to an existing user
    user_with_role = client.users.add_role_to_user_name(user.name, "Writer")
    print(f"Added role 'Writer' to {user_with_role.name}")

    # Update roles of a user (replace all roles)
    user_with_updated_roles = client.users.update_role_to_user_name(user.name, ["Administrator", "Writer"])
    print(f"Updated roles for {user_with_updated_roles.name}")

    # Remove certain roles from a user
    user_with_removed_roles = client.users.remove_role_from_user_name(user.name, "Reader")
    print(f"Removed role 'Reader' from {user_with_removed_roles.name}")

    # Retrieve a user by username
    retrieved_user = client.users.get_by_name(user.name)
    print(f"Retrieved user: {retrieved_user.name}")

    # Retrieve all users
    all_users = client.users.get_all()
    print(f"Total users: {len(all_users)}")

    # Validate if a full name or username is already in use
    try:
        existing_check = client.users.get_by_name("admin_user")
        print(f"User 'admin_user' already exists.")
    except Exception:
        print("User does not exist.")

    # Get roles associated with a user
    user_roles = client.users.get_roles_associated_with_user_name(user.name)
    print(f"Roles for {user.name}: {user_roles}")

    # Get users by their role
    users_by_role = client.users.get_users_by_role("Administrator")
    print(f"Users with 'Administrator' role: {len(users_by_role)}")

    # Delete a single user
    deleted_single = client.users.delete(user.name)
    print(f"Deleted user: {user.name}")

    # Delete multiple users (simulate with new users if needed, but here we assume some exist)
    # Note: In real scenario, ensure users exist before deletion
    try:
        deleted_multiple = client.users.delete_multiple([
            {"name": "user1"},
            {"name": "user2"}
        ])
        print(f"Deleted multiple users.")
    except Exception as e:
        print(f"Error deleting multiple users: {e}")

if __name__ == "__main__":
    main()