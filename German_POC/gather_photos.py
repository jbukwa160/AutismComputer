import os
import time
import threading
import re
import pyautogui
from pynput import keyboard
from typing import Union
from PIL import Image

# Set up directories and initial variables
count_left = 0
count_right = 0
count_nothing = 0
os.makedirs("images/left", exist_ok=True)
os.makedirs("images/right", exist_ok=True)
os.makedirs("images/nothing", exist_ok=True)

def get_last_count(directory):
    files = os.listdir(directory)
    # Use regex to find filenames in the format "action-<number>.png"
    numbers = [int(re.search(r'action-(\d+)\.png', file).group(1)) for file in files if re.match(r'action-(\d+)\.png', file)]
    return max(numbers) if numbers else 0

count_left = get_last_count("images/left")
count_right = get_last_count("images/right")
count_nothing = get_last_count("images/nothing")

should_listen = False
held_keys = set()
screenshot_interval = 0.01
last_screenshot_time = time.time()

# Initialize keyboard controller for press/release
controller = keyboard.Controller()

def is_key_allowed(key: Union[keyboard.Key, keyboard.KeyCode]):
    try:
        return key == keyboard.Key.space or key.char in {"a", "d"}
    except AttributeError:
        return False

def get_action_label():
    if "a" in held_keys:
        return "left"
    elif "d" in held_keys:
        return "right"
    else:
        return "nothing"

def capture_screenshot(action_label):
    global count_left, count_right, count_nothing, last_screenshot_time
    current_time = time.time()
    if current_time - last_screenshot_time > screenshot_interval:
        # Capture screenshot using PIL directly (adjust for your setup)
        screenshot = pyautogui.screenshot()
        if action_label == "left":
            count_left += 1
            filename = f"images/left/action-{count_left}.png"
        elif action_label == "right":
            count_right += 1
            filename = f"images/right/action-{count_right}.png"
        else:
            count_nothing += 1
            filename = f"images/nothing/action-{count_nothing}.png"
        screenshot.save(filename)
        last_screenshot_time = current_time

def screenshot_thread():
    while should_listen:
        action_label = get_action_label()
        capture_screenshot(action_label)
        time.sleep(0.1)

def maintain_speed():
    while should_listen:
        controller.press("w")
        time.sleep(0.05)
        controller.release("w")
        time.sleep(0.05)

def on_key_press(key: Union[keyboard.Key, keyboard.KeyCode]):
    global should_listen, held_keys
    if key == keyboard.Key.delete:
        should_listen = not should_listen
        if should_listen:
            threading.Thread(target=screenshot_thread, daemon=True).start()
            threading.Thread(target=maintain_speed, daemon=True).start()
        else:
            held_keys.clear()
            controller.release("w")
        print("Listening toggled:", should_listen)
        return
    if key == keyboard.Key.esc:
        print("Stopped listening.")
        keyboard_listener.stop()
        return
    if is_key_allowed(key) and should_listen:
        if hasattr(key, 'char'):
            held_keys.add(key.char)
            capture_screenshot(get_action_label())

def on_key_release(key: Union[keyboard.Key, keyboard.KeyCode]):
    if is_key_allowed(key) and should_listen:
        if hasattr(key, 'char'):
            held_keys.discard(key.char)

keyboard_listener = keyboard.Listener(on_press=on_key_press, on_release=on_key_release)
print("Started listening for keys. Press 'delete' to toggle listening mode, 'esc' to stop.")
keyboard_listener.start()
keyboard_listener.join()
