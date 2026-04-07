import bcrypt
import getpass

def hash_password(password):
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
    return hashed.decode('utf-8')

if __name__ == "__main__":
    print("=== Password Hash Generator ===")
    password = getpass.getpass("Enter password: ")
    hashed = hash_password(password)
    print(f"\nYour bcrypt hash:\n{hashed}")
    print("\nCopy this hash into config/auth_config.yaml")