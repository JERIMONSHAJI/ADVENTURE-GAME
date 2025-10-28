import time
import spacy
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("Warning: vaderSentiment not installed. Sentiment analysis disabled.")

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Error: Please install spaCy model with: python -m spacy download en_core_web_sm")
    exit(1)

# Initialize VADER if available
vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None

def print_slow(text):
    """Prints text slowly for dramatic effect."""
    for char in text:
        print(char, end='', flush=True)
        time.sleep(0.05)
    print()

def introduction():
    """Displays the game introduction."""
    print_slow("You wake up in a mystical forest, surrounded by towering trees and a faint, eerie mist.")
    print_slow("The air is thick with mystery. You hear distant whispers and the rustle of leaves.")
    print_slow("You see three paths: one to a traveler, another to a dark cave, and the last to dense woods.")
    print()

def get_sentiment(text):
    """Get sentiment using VADER if available, else neutral."""
    if not VADER_AVAILABLE or not vader:
        return 0.0
    scores = vader.polarity_scores(text)
    return scores["compound"]

def analyze_intent(text, context, inventory=None):
    """Improved intent analysis using spaCy with context-aware keyword and phrase search."""
    text_lower = text.lower().strip()
    doc = nlp(text_lower)
    
    sentiment = get_sentiment(text)

    # Comprehensive keyword lists - search in all tokens and lemmas
    all_tokens = [token.text for token in doc]
    all_lemmas = [token.lemma_ for token in doc]

    # Intent keywords (expanded)
    fight_keywords = ["fight", "attack", "battle", "combat", "kill", "slay", "strike"]
    run_keywords = ["run", "flee", "escape", "retreat", "back", "away"]
    traveler_keywords = ["traveler", "talk", "speak", "man", "old man", "person"]
    cave_keywords = ["cave", "dark", "monster"]
    woods_keywords = ["woods", "forest", "dense", "trees"]
    map_keywords = ["map", "escape", "path", "way out", "leave"]
    cave_info_keywords = ["danger", "information", "tell", "warn", "cave", "monster", "secret", "secrets", "ask", "about", "info"]
    sword_keywords = ["sword", "magic sword", "weapon", "blade"]
    gold_keywords = ["gold", "treasure", "chest", "riches"]
    magic_word_keywords = ["lumina", "luminara", "light", "glow"]

    # Special handling for "yes" in woods context when only sword is available
    if context == "woods" and inventory and inventory.get("gold", False) and not inventory.get("magic_sword", False):
        if "yes" in all_tokens or "yes" in all_lemmas:
            return "sword", sentiment

    # Context-aware check for "cave"
    if "cave" in all_tokens or "cave" in all_lemmas:
        if context == "traveler":
            return "cave_info", sentiment
        elif context == "forest":
            return "cave", sentiment

    # Check for specific phrases in raw text for robustness
    if context == "forest" and any(phrase in text_lower for phrase in ["to the cave", "explore cave", "go to cave", "enter cave"]):
        return "cave", sentiment
    if context == "traveler" and any(phrase in text_lower for phrase in ["about the cave", "ask about the cave", "tell me about the cave", "cave secrets", "secrets of the cave"]):
        return "cave_info", sentiment

    # Check fight/run first for cave context
    if any(kw in all_tokens or kw in all_lemmas for kw in fight_keywords):
        return "fight", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in run_keywords):
        return "run", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in magic_word_keywords):
        return "magic_word", sentiment

    # Other intents with partial matching
    if any(kw in all_tokens or kw in all_lemmas for kw in traveler_keywords):
        return "traveler", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in woods_keywords):
        return "woods", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in map_keywords):
        return "map", sentiment
    if context == "traveler" and any(kw in all_tokens or kw in all_lemmas for kw in cave_info_keywords):
        return "cave_info", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in sword_keywords):
        return "sword", sentiment
    if any(kw in all_tokens or kw in all_lemmas for kw in gold_keywords):
        return "gold", sentiment

    return None, sentiment

def get_user_action(context, inventory=None):
    """Prompts user for free-text input and determines action based on intent and context."""
    if context == "forest":
        print_slow("Where do you want to go? (e.g., 'talk to traveler', 'explore cave', 'venture into woods')")
    elif context == "cave":
        print_slow("What do you do? (e.g., 'fight the monster', 'run away')")
    elif context == "woods":
        if inventory.get("gold", False) and inventory.get("magic_sword", False):
            print_slow("The chest is empty—you've already taken everything!")
            return "empty"
        elif inventory.get("gold", False):
            print_slow("Do you take the magic sword? (e.g., 'take the sword', 'yes')")
        elif inventory.get("magic_sword", False):
            print_slow("Do you take the gold? (e.g., 'take the gold')")
        else:
            print_slow("Do you take the magic sword or the gold? (e.g., 'take the sword', 'take the gold')")
    elif context == "traveler":
        print_slow("What do you want? (e.g., 'take the map', 'ask about the cave')")
    
    while True:
        action = input("Your choice: ").strip()
        intent, sentiment = analyze_intent(action, context, inventory)
        
        # Emotion-based responses and action modification
        if sentiment < -0.3:
            print_slow("You seem scared or hesitant... The shadows whisper doubts in your mind.")
            if context == "cave" and intent == "fight":
                print_slow("Your fear makes you hesitate. Do you still want to fight, or run?")
                confirm = input("Confirm fight (yes/no): ").strip().lower()
                if confirm in ['no', 'n', 'run']:
                    intent = "run"
            elif context == "cave" and intent is None:
                intent = "run"  # Auto-run if unclear and scared
            elif context == "woods" and intent == "sword":
                print_slow("A chill runs down your spine. Are you sure about the sword? It feels... cursed.")
                confirm = input("Confirm taking sword (yes/no): ").strip().lower()
                if confirm in ['no', 'n'] and not inventory.get("gold", False):
                    intent = "gold"  # Default to gold if available
                elif confirm in ['no', 'n']:
                    intent = None  # No valid choice if gold taken
        elif sentiment > 0.3:
            print_slow("Your confidence surges like a warrior's roar!")
            if context == "cave" and intent == "fight":
                print_slow("Your boldness ignites your spirit!")
            elif context == "woods" and intent == "sword":
                print_slow("Your resolve strengthens your grip on the sword!")
        elif abs(sentiment) > 0.1:
            if sentiment > 0:
                print_slow("You feel determined.")
            else:
                print_slow("A chill of doubt creeps in.")
        
        # Magic word check for sword
        if context == "woods" and intent == "sword" and inventory and not inventory.get("knows_magic_word", False):
            return "unconscious"
        
        # Validate intent based on context
        if context == "forest" and intent in ["traveler", "cave", "woods"]:
            return intent
        elif context == "cave" and intent in ["fight", "run"]:
            return intent
        elif context == "woods":
            if intent == "unconscious":
                return intent
            if inventory.get("gold", False) and inventory.get("magic_sword", False):
                return "empty"
            if intent == "sword" and not inventory.get("magic_sword", False):
                return intent
            if intent == "gold" and not inventory.get("gold", False):
                return intent
            print_slow("Unclear or invalid choice. Try 'sword', 'yes', or 'gold' (if available).")
        elif context == "traveler" and intent in ["map", "cave_info"]:
            return intent
        else:
            if context == "traveler":
                print_slow("Unclear choice. Try 'take the map', 'cave', 'secrets', 'ask about the cave', or 'tell me about the cave'.")
            elif context == "cave":
                print_slow("Unclear choice. Try again with keywords like 'fight' or 'run'.")
            elif context == "woods":
                print_slow("Unclear or invalid choice. Try 'sword', 'yes', or 'gold' (if available).")
            else:
                print_slow("Unclear choice. Try 'talk to traveler', 'explore cave', 'venture into woods', or 'cave'.")
            continue  # Ensure loop continues for invalid input

def traveler_encounter(inventory):
    """Handles interaction with the traveler - gives magic word with cave info."""
    print_slow("You approach the traveler, an old man with a weathered cloak, sitting by a small fire.")
    print_slow("He offers: 'I can give you a map to escape, or reveal the secrets of the cave.'")
    
    intent = get_user_action("traveler", inventory)
    
    if intent == "map":
        print_slow("The traveler hands you an ancient map. You follow it and escape the forest.")
        if inventory.get("gold", False) and inventory.get("crown", False):
            print_slow("You escape with a pile of gold and the legendary crown, a true hero of wealth and glory!")
        elif inventory.get("gold", False):
            print_slow("You escape with a pile of gold, wealthy and safe, but the legendary crown remains unclaimed.")
        elif inventory.get("crown", False):
            print_slow("You escape with the legendary crown, a symbol of your heroic destiny, but without the forest's gold.")
        else:
            print_slow("Congratulations! You are safe, but you didn't claim the gold or the legendary crown.")
        inventory["traveler_gone"] = True  # Traveler vanishes after giving map
        return True  # Game ends
    else:  # cave_info
        print_slow("The traveler leans close and whispers: 'A fearsome monster guards the cave.'")
        print_slow("'In the woods lies a magic sword that can defeat it.'")
        print_slow("'But beware! The sword is cursed—only the word \"LUMINA\" can lift its curse.'")
        print_slow("You memorize the magic word and return to the forest clearing.")
        inventory["knows_magic_word"] = True
        inventory["traveler_gone"] = True  # Traveler vanishes after giving info
        return False  # Return to forest

def woods_encounter(inventory):
    """Handles exploration of the woods with magic word requirement and item availability."""
    print_slow("You venture into the dense woods, where the trees seem to whisper secrets.")
    
    # Check inventory to determine chest contents
    has_gold = inventory.get("gold", False)
    has_sword = inventory.get("magic_sword", False)
    
    if has_gold and has_sword:
        print_slow("The chest is empty—you've already taken the sword and gold!")
        print_slow("You return to the forest clearing.")
        if inventory.get("crown", False):
            print_slow("With the legendary crown already in your possession, you feel the forest's magic guiding you.")
        return False
    elif has_gold:
        print_slow("The chest contains only a glowing magic sword, as you already took the gold.")
    elif has_sword:
        print_slow("The chest contains only a pile of glittering gold, as you already took the sword.")
    else:
        print_slow("You find a chest buried under roots, containing a glowing magic sword and a pile of glittering gold.")
        print_slow("You can only carry one—choose wisely!")
    
    intent = get_user_action("woods", inventory)
    
    if intent == "unconscious":
        print_slow("You reach for the sword, unaware of the curse.")
        print_slow("A surge of dark energy overwhelms you! You fall unconscious.")
        print_slow("You wake up back in the forest clearing, empty-handed.")
    elif intent == "sword" and inventory.get("knows_magic_word", False) and not has_sword:
        print_slow("You whisper 'LUMINA' and the curse lifts! The sword is yours.")
        print_slow("Its blade hums with ancient power.")
        inventory["magic_sword"] = True
        print_slow("You return to the forest clearing.")
        if inventory.get("crown", False):
            print_slow("The legendary crown in your possession pulses, resonating with the sword’s magic.")
    elif intent == "sword" and not inventory.get("knows_magic_word", False):
        print_slow("You reach for the sword, unaware of the curse.")
        print_slow("A surge of dark energy overwhelms you! You fall unconscious.")
        print_slow("You wake up back in the forest clearing, empty-handed.")
    elif intent == "gold" and not has_gold:
        print_slow("You take the gold, its weight reassuring in your hands.")
        inventory["gold"] = True
        print_slow("You return to the forest clearing.")
        if inventory.get("crown", False):
            print_slow("The legendary crown gleams alongside your newfound wealth.")
    elif intent == "empty":
        # Already handled by description
        pass
    else:
        print_slow("You can't take that—it's either already taken or not available.")
        print_slow("You return to the forest clearing.")
        if inventory.get("crown", False):
            print_slow("The legendary crown in your possession pulses with untapped power.")
    
    return False

def cave_encounter(inventory):
    """Handles exploration of the cave."""
    print_slow("You enter the dark cave, where the air grows cold and a low growl echoes.")
    print_slow("A massive, shadowy monster emerges, its eyes glowing with malice!")
    
    intent = get_user_action("cave", inventory)
    
    if intent == "fight":
        if inventory.get("magic_sword", False):
            print_slow("You draw the magic sword, its blade humming with arcane power.")
            print_slow("With a mighty swing, you strike the monster, and it lets out a bone-shaking roar!")
            print_slow("The beast collapses, its form dissolving into a swirling mist of shadow and embers.")
            print_slow("As the air clears, a radiant legendary crown materializes, pulsing with ancient magic.")
            print_slow("You claim the crown and emerge victorious, a hero crowned by destiny!")
            inventory["crown"] = True
            return True
        else:
            print_slow("You try to fight the monster with your bare hands, but it's too powerful.")
            print_slow("The monster overwhelms you... You have died.")
            return True
    else:  # run
        print_slow("You turn and sprint out of the cave, heart pounding, back to the forest clearing.")
        if inventory.get("crown", False):
            print_slow("The legendary crown in your possession pulses, urging you to face your fears.")
        return False

def main():
    """Main game loop."""
    inventory = {}
    game_over = False
    
    introduction()
    
    while not game_over:
        intent = get_user_action("forest", inventory)
        
        if intent == "traveler":
            if inventory.get("traveler_gone", False):
                print_slow("You return to the spot, but the traveler is gone. Only cold ashes remain where the fire once burned.")
            else:
                game_over = traveler_encounter(inventory)
        elif intent == "cave":
            game_over = cave_encounter(inventory)
        elif intent == "woods":
            game_over = woods_encounter(inventory)
        print()

    print_slow("Game Over.")

if __name__ == "__main__":
    main()