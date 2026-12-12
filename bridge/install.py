"""Install the diep-rl agent bridge into a diepcustom checkout.

    python bridge/install.py ../refs/diepcustom          # copy the bridge and hook it into src/index.ts
    python bridge/install.py ../refs/diepcustom --remove # undo

The checkout is modified in place: src/AgentBridge.ts is added and one line is
inserted in src/index.ts after the FFA game is created. Nothing from diepcustom
is copied into this repository.
"""
import os
import shutil
import sys

HOOK = '    require("./AgentBridge").attach(ffa); // diep-rl agent bridge\n'
ANCHOR = 'const ffa = new GameServer(FFAArena, "FFA");'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    root = os.path.abspath(args[0])
    index = os.path.join(root, "src", "index.ts")
    dest = os.path.join(root, "src", "AgentBridge.ts")
    if not os.path.isfile(index):
        sys.exit(f"{index} not found: pass the path of a diepcustom checkout")
    src = open(index).read()
    if "--remove" in sys.argv:
        open(index, "w").write(src.replace(HOOK, ""))
        if os.path.exists(dest):
            os.remove(dest)
        print("bridge removed from", root)
        return
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "AgentBridge.ts"), dest)
    if HOOK not in src:
        if ANCHOR not in src:
            sys.exit("could not find the FFA game creation line in src/index.ts; diepcustom may have changed")
        i = src.index(ANCHOR) + len(ANCHOR)
        src = src[:i] + "\n" + HOOK.rstrip("\n") + src[i:]
        open(index, "w").write(src)
    print("bridge installed in", root)
    print("next: cd", root, "&& npm install && DIEPRL_AGENTS=4 npm run server")


if __name__ == "__main__":
    main()
