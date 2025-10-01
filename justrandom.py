import random
import time

# ----------------------------
# Classes for the game objects
# ----------------------------
class Player:
    def __init__(self, name):
        self.name = name
        self.health = 100
        self.inventory = []

    def take_damage(self, amount):
        self.health -= amount
        print(f"{self.name} took {amount} damage! Health is now {self.health}.")

    def heal(self, amount):
        self.health += amount
        print(f"{self.name} healed {amount} points! Health is now {self.health}.")

    def add_item(self, item):
        self.inventory.append(item)
        print(f"{self.name} picked up {item}.")

class Enemy:
    def __init__(self, name, health, damage):
        self.name = name
        self.health = health
        self.damage = damage

    def attack(self, player):
        print(f"{self.name} attacks {player.name} for {self.damage} damage!")
        player.take_damage(self.damage)

# ----------------------------
# Game functions
# ----------------------------
def print_slow(text, delay=0.05):
    for char in text:
        print(char, end='', flush=True)
        time.sleep(delay)
    print()

def encounter_enemy(player):
    enemies = [
        Enemy("Goblin", 30, 10),
        Enemy("Orc", 50, 15),
        Enemy("Dragon", 100, 25)
    ]
    enemy = random.choice(enemies)
    print_slow(f"A wild {enemy.name} appears!")

    while enemy.health > 0 and player.health > 0:
        action = input("Do you want to (A)ttack or (R)un? ").lower()
        if action == "a":
            damage = random.randint(5, 20)
            enemy.health -= damage
            print(f"You dealt {damage} damage to {enemy.name}. Enemy health is now {enemy.health}")
            if enemy.health <= 0:
                print(f"You defeated the {enemy.name}!")
                loot = random.choice(["Gold Coin", "Potion", "Sword"])
                player.add_item(loot)
                break
            enemy.attack(player)
        elif action == "r":
            success = random.random()
            if success > 0.5:
                print("You escaped successfully!")
                break
            else:
                print("Failed to escape!")
                enemy.attack(player)
        else:
            print("Invalid action. Choose 'A' or 'R'.")

def explore(player):
    print_slow("You explore the area...")
    event = random.random()
    if event < 0.5:
        encounter_enemy(player)
    else:
        loot = random.choice(["Gold Coin", "Potion", "Shield"])
        print_slow(f"You found a {loot}!")
        player.add_item(loot)

def use_item(player):
    if not player.inventory:
        print("You have no items to use.")
        return
    print("Your items:")
    for i, item in enumerate(player.inventory):
        print(f"{i + 1}. {item}")
    choice = input("Select item to use: ")
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(player.inventory):
            item = player.inventory.pop(idx)
            if item == "Potion":
                player.heal(20)
            else:
                print(f"You used {item}, but nothing happened.")
        else:
            print("Invalid selection.")
    else:
        print("Invalid input.")

# ----------------------------
# Main game loop
# ----------------------------
def main():
    print_slow("Welcome to the Adventure Game!")
    name = input("Enter your character's name: ")
    player = Player(name)
    
    while player.health > 0:
        print("\n--- Main Menu ---")
        print("1. Explore")
        print("2. Use Item")
        print("3. Check Status")
        print("4. Quit Game")
        choice = input("Choose an action: ")
        
        if choice == "1":
            explore(player)
        elif choice == "2":
            use_item(player)
        elif choice == "3":
            print(f"Name: {player.name}")
            print(f"Health: {player.health}")
            print(f"Inventory: {player.inventory}")
        elif choice == "4":
            print_slow("Thanks for playing! Goodbye.")
            break
        else:
            print("Invalid choice. Try again.")

        if player.health <= 0:
            print_slow("You have been defeated... Game Over!")

if __name__ == "__main__":
    main()
