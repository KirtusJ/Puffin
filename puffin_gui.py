"""Start Puffin's local desktop application."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "torch-cpu", "cuda"), default="cpu")
    parser.add_argument("--map", action="store_true", help="open just the CPU checkpoint comparison")
    args = parser.parse_args()
    if args.map and args.device != "cpu":
        parser.error("The network map uses the NumPy CPU reader.")
    try:
        import tkinter as tk
    except ImportError:
        parser.error("This window needs Python with Tk support. You can also use puffin.py.")
    from gui.desktop import PuffinWindow

    try:
        root = tk.Tk()
    except tk.TclError as error:
        parser.error(f"Can't open a desktop window ({error}). You can also use puffin.py.")
    if args.map:
        from gui.network import open_network
        root.withdraw()
        window = open_network(root)
        window.bind("<Destroy>", lambda e: root.after_idle(root.quit) if e.widget is window else None)
    else:
        PuffinWindow(root, args.device)
    root.mainloop()
    if args.map:
        root.destroy()


if __name__ == "__main__":
    main()
