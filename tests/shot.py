# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Screenshot driver — headless chromium + selenium.
Usage: uv run python tests/shot.py [WxH] [scenario...] — writes tests/shots/*.png
e.g. `shot.py 840x700 simulate` shoots at a 840px-wide window.
"""
import json, os, sys, time, subprocess, urllib.request
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains

BASE = os.environ.get("QFIT_BASE", "http://127.0.0.1:8401")   # e.g. a dev daemon on another port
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
    # drop on a visible machine node — offsets are from the element center
    # and .machine itself can be taller than the viewport (silent misdrop)
    tgt = d.find_element(By.CSS_SELECTOR, ".mch-node")
    d.execute_script("arguments[0].scrollIntoView({block:'start'});", tgt)
    time.sleep(0.3)
    ac = ActionChains(d)
    ac.move_to_element(src).pause(0.15).click_and_hold().pause(0.15)
    ac.move_to_element_with_offset(tgt, 20, 20).pause(0.3).release().perform()
    time.sleep(0.8)

SCENARIOS = {}

def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn

def sim_mode(d):
    """leave live (the default mode) → plain simulation canvas"""
    if d.execute_script("return !!(window.QFIT && QFIT.live)"):
        d.find_element(By.CSS_SELECTOR, "#btn-live").click()
        time.sleep(0.6)

@scenario
def empty(d):
    pass

@scenario
def one(d):
    sim_mode(d)
    assert add_model(d, "llama3.1:8b"), "llama card not found"

@scenario
def multi(d):
    sim_mode(d)
    for m in ["llama3.1:8b", "gemma4:e2b", "bielik"]:
        assert add_model(d, m), f"no {m}"

@scenario
def bigctx(d):
    sim_mode(d)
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
def live(d):
    """live is the default mode — just let the live data settle"""
    time.sleep(1.5)

@scenario
def simulate(d):
    """'simulate this state' → the loadout should show the real,
    resident models with their measured footprints"""
    d.find_element(By.CSS_SELECTOR, "#btn-capture").click()
    time.sleep(2.0)

@scenario
def simcard(d):
    """captured state with the first model card opened (knobs, file size, placement)"""
    simulate(d)
    d.find_element(By.CSS_SELECTOR, ".lm-head").click()
    time.sleep(0.6)

@scenario
def tucked(d):
    """collapse the palette strip → machine gets the whole height"""
    b = d.find_element(By.CSS_SELECTOR, "#pal-shrink")
    b.click()
    time.sleep(0.5)

@scenario
def verifytab(d):
    d.find_element(By.CSS_SELECTOR, 'a[data-nav="verify"]').click()
    time.sleep(1.5)
    # expand the first verification card
    try:
        d.find_element(By.CSS_SELECTOR, ".vcard .v-head").click()
        time.sleep(0.6)
    except Exception:
        pass

@scenario
def config(d):
    """ollama settings, their files and the checks"""
    d.get(BASE + "/#/config"); d.refresh()
    time.sleep(2.0)

@scenario
def configvar(d):
    """deep link to one setting, opened"""
    d.get(BASE + "/#/config/OLLAMA_HOST"); d.refresh()
    time.sleep(2.0)

@scenario
def drag(d):
    """drag a palette card onto the machine (tests drop hit-testing)"""
    sim_mode(d)
    drag_to_machine(d, "llama3.1:8b")

@scenario
def inspect(d):
    """click a GPU node → btop-style inspector popup"""
    sim_mode(d)
    assert add_model(d, "llama3.1:8b")
    n = d.find_elements(By.CSS_SELECTOR, ".mch-node")
    assert n, "no machine nodes"
    n[min(4, len(n) - 1)].click()   # cpu, dimms, disk, ram, gpu0 …
    time.sleep(0.7)

@scenario
def overload(d):
    sim_mode(d)
    for m in ["qwen4-1m", "qwen3.8-256k", "bielik", "llama3.1"]:
        assert add_model(d, m), f"no {m}"

def _node_pop(d, idx, tipid):
    """open node-popup #idx (cpu0 ram1 disk2 psu3 gpu0=4 …) + hover a rich-tip row"""
    nodes = d.find_elements(By.CSS_SELECTOR, ".mch-node")
    assert len(nodes) > idx, "machine node missing"
    nodes[idx].click()
    time.sleep(0.7)
    row = d.find_element(By.CSS_SELECTOR, f'.npop [data-tipid="{tipid}"]')
    ActionChains(d).move_to_element(row).perform()
    time.sleep(0.6)

@scenario
def tipstore(d):
    """model-store popup + rich tooltip on an ollama-runtime row"""
    _node_pop(d, 2, "ollama.kv")

@scenario
def tipgpu(d):
    """gpu popup + rich tooltip on the vram meter"""
    _node_pop(d, 4, "gpu.vram")

@scenario
def tipseg(d):
    """gpu popup + rich tooltip on a resident segment row"""
    _node_pop(d, 4, "seg.weights")

@scenario
def tipcpu(d):
    """cpu popup + rich tooltip"""
    _node_pop(d, 0, "cpu.loadavg")

@scenario
def tipram(d):
    """ram-dimms popup + rich tooltip"""
    _node_pop(d, 1, "ram.reserve")

@scenario
def tippsu(d):
    """psu popup + rich tooltip on the est-draw row"""
    _node_pop(d, 3, "psu.draw")

@scenario
def tipsim(d):
    """simulated plan → gpu popup + rich tooltip on a kv segment"""
    sim_mode(d)
    assert add_model(d, "llama3.1:8b"), "llama card not found"
    _node_pop(d, 4, "seg.kv")

if __name__ == "__main__":
    # usage: shot.py [WxH] [scenario...] — e.g. shot.py 840x700 simulate
    args = sys.argv[1:]
    size = None
    if args and "x" in args[0] and args[0].split("x")[0].isdigit():
        w, h = args.pop(0).split("x")
        size = (int(w), int(h))
    which = args or list(SCENARIOS)
    d = driver()
    try:
        if size:
            d.set_window_size(*size)
        tag = f"{size[0]}w_" if size else ""
        login(d)
        for w in which:
            SCENARIOS[w](d)
            time.sleep(0.4)
            shot(d, tag + w)
            # reset between scenarios
            d.get(BASE + "/"); time.sleep(1.0)
    finally:
        d.quit()
