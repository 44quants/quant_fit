"""Screenshot driver — headless chromium + selenium.
Usage: uv run python tests/shot.py [scenario] — writes tests/shots/*.png
"""
import json, sys, time, subprocess, urllib.request
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains

BASE = "http://127.0.0.1:8401"
OUT = Path(__file__).parent / "shots"
OUT.mkdir(exist_ok=True)
TOKEN = Path("~/.config/quantfit/token").expanduser().read_text().strip()

def driver():
    o = Options()
    o.binary_location = "/usr/bin/chromium"
    for a in ["--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
              "--window-size=1680,1050", "--force-device-scale-factor=1",
              "--disable-gpu"]:
        o.add_argument(a)
    return webdriver.Chrome(service=Service("/usr/bin/chromedriver"), options=o)

def login(d):
    d.get(BASE + "/login")
    d.execute_script(
        "return fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify({token:arguments[0]})}).then(r=>r.ok)", TOKEN)
    d.get(BASE + "/")
    time.sleep(1.2)

def shot(d, name):
    p = OUT / f"{name}.png"
    d.save_screenshot(str(p))
    print("shot:", p)

def add_model(d, name, ctx=None):
    """click a palette card by name"""
    els = d.find_elements(By.CSS_SELECTOR, ".mcard .mname, .tagrow")
    for e in els:
        if name in e.text:
            e.click()
            time.sleep(0.7)
            return True
    return False

def drag_to_machine(d, name):
    """pointer-drag a palette card onto the machine svg"""
    els = d.find_elements(By.CSS_SELECTOR, ".mcard")
    src = None
    for e in els:
        if name in e.text:
            src = e; break
    assert src, f"no mcard {name}"
    tgt = d.find_element(By.CSS_SELECTOR, "#machine-svg")
    ac = ActionChains(d)
    ac.move_to_element(src).pause(0.15).click_and_hold().pause(0.15)
    ac.move_to_element_with_offset(tgt, 200, 300).pause(0.3).release().perform()
    time.sleep(0.8)

SCENARIOS = {}

def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn

@scenario
def empty(d):
    pass

@scenario
def one(d):
    assert add_model(d, "llama3.1:8b"), "llama card not found"

@scenario
def multi(d):
    for m in ["llama3.1:8b", "gemma4:e2b", "bielik"]:
        assert add_model(d, m), f"no {m}"

@scenario
def bigctx(d):
    assert add_model(d, "llama3.1:8b")
    # open the card and crank ctx via JS (native = 131072)
    d.execute_script("""
      const lm=[...document.querySelectorAll('.lm-head')].find(e=>e.textContent.includes('llama3.1'));
      if(lm) lm.click();
    """)
    time.sleep(0.4)
    d.execute_script("""
      const s=document.querySelector('.lm.open input[type=range]');
      s.value=100; s.dispatchEvent(new Event('input',{bubbles:true}));
    """)
    time.sleep(0.9)

@scenario
def overload(d):
    for m in ["qwen4-256k", "qwen3.8-256k", "bielik", "llama3.1"]:
        assert add_model(d, m), f"no {m}"

if __name__ == "__main__":
    which = sys.argv[1:] or list(SCENARIOS)
    d = driver()
    try:
        login(d)
        for w in which:
            SCENARIOS[w](d)
            time.sleep(0.4)
            shot(d, w)
            # reset between scenarios
            d.get(BASE + "/"); time.sleep(1.0)
    finally:
        d.quit()
