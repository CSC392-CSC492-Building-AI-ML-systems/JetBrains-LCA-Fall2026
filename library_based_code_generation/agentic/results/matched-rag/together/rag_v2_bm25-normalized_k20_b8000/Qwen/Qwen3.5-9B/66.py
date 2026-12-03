import os
from hpeOneView import OneViewClient
from hpeOneView.exceptions import HPEOneViewException

def main():
    # Initialize the client using a configuration file
    config_file = os.path.join(os.path.dirname(__file__), 'config.json')
    client = OneViewClient(config_file=config_file)

    try:
        # 1. Create a Scope
        scope_data = {
            "name": "TestScope",
            "description": "A test scope for demonstration",
            "type": "scope"
        }
        scope = client.scopes.create(scope_data)
        print(f"Created Scope: {scope.name}")

        # 2. Create a User with specific permissions (initial role assignment)
        user_data = {
            "userName": "admin_user",
            "password": "SecurePass123!",
            "roles": ["Administrator"]
        }
        created_user = client.users.create(user_data)
        print(f"Created User: {created_user.userName}")

        # 3. Create multiple users with different permissions
        users_to_create = [
            {"userName": "user1", "password": "Pass1", "roles": ["Reader"]},
            {"userName": "user2", "password": "Pass2", "roles": ["Writer"]},
            {"userName": "user3", "password": "Pass3", "roles": ["Administrator", "Reader"]}
        ]
        created_users = client.users.create_multiple(users_to_create)
        print(f"Created {len(created_users)} users.")

        # 4. Update the user's password
        update_user_data = {
            "userName": "admin_user",
            "password": "NewSecurePass456!"
        }
        updated_user = client.users.update(update_user_data)
        print(f"Updated password for user: {updated_user.userName}")

        # 5. Add a new role to an existing user
        add_role_data = {
            "userName": "user1",
            "roles": ["Reader", "Writer"]
        }
        user_with_new_role = client.users.add_role_to_user_name(add_role_data)
        print(f"Added role to user: {user_with_new_role.userName}")

        # 6. Update the roles of a user (replace all roles)
        update_roles_data = {
            "userName": "user2",
            "roles": ["Administrator"]
        }
        user_with_updated_roles = client.users.update_role_to_user_name(update_roles_data)
        print(f"Updated roles for user: {user_with_updated_roles.userName}")

        # 7. Remove certain roles from a user
        remove_role_data = {
            "userName": "user3",
            "roles": ["Reader"]
        }
        user_with_removed_roles = client.users.remove_role_to_user_name(remove_role_data)
        print(f"Removed roles from user: {user_with_removed_roles.userName}")

        # 8. Retrieve a user by their username
        retrieved_user = client.users.get_by_name("admin_user")
        print(f"Retrieved user: {retrieved_user.userName}")

        # 9. Retrieve all users
        all_users = client.users.get_all()
        print(f"Total users retrieved: {len(all_users)}")

        # 10. Validate if a full name or username is already in use
        # Note: The library typically handles this during creation, but we can check existence
        try:
            existing_check = client.users.get_by_name("admin_user")
            print(f"Validation: User 'admin_user' already exists.")
        except HPEOneViewException:
            print("Validation: User does not exist.")

        # 11. Get the roles associated with a user
        roles_for_user = client.users.get_role_associated_with_user_name("user1")
        print(f"Roles for user1: {roles_for_user}")

        # 12. Get users by their role
        users_by_role = client.users.get_user_by_role("Reader")
        print(f"Users with 'Reader' role: {len(users_by_role)}")

        # 13. Delete a single user
        delete_single_user = client.users.delete_by_name("user2")
        print(f"Deleted single user: user2")

        # 14. Delete multiple users
        users_to_delete = ["user1", "user3"]
        deleted_users = client.users.delete_multiple(users_to_delete)
        print(f"Deleted multiple users: {deleted_users}")

    except HPEOneViewException as e:
        print(f"An error occurred: {e}")
    finally:
        # Optional: Clean up the scope created at the beginning if it still exists
        try:
            client.scopes.delete_by_name("TestScope")
            print("Cleaned up test scope.")
        except HPEOneViewException:
            pass

if __name__ == "__main__":
    main()