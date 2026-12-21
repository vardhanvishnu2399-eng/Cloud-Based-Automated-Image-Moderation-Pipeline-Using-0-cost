from getpass import getpass
import sys

from app import create_admin_account


def main() -> int:
    """Interactively create a hashed admin user in the local SQLite database."""
    print("Create Admin Account (Image Moderation Project)")
    print("-----------------------------------------------")

    username = input("Admin username (min 3 characters): ").strip()
    if len(username) < 3:
        print("Error: Username must be at least 3 characters long.")
        return 1

    password = getpass("Password (min 8 characters, input hidden): ")
    confirm = getpass("Confirm password: ")
    if password != confirm:
        print("Error: Passwords do not match.")
        return 1

    try:
        create_admin_account(username, password)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Success: Admin account '{username}' created and password hashed in moderation.db.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
