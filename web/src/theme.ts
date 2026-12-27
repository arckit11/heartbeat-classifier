type Theme = "paper" | "night";

/** The button names the theme it switches to. The first theme is set in index.html. */
export function startTheme(button: HTMLButtonElement): void {
  const root = document.documentElement;
  const current = (): Theme => (root.dataset["theme"] === "night" ? "night" : "paper");
  const label = () => {
    button.textContent = current() === "night" ? "Paper" : "Night";
    button.setAttribute("aria-label", `Switch to the ${button.textContent.toLowerCase()} theme`);
  };
  button.addEventListener("click", () => {
    const next: Theme = current() === "night" ? "paper" : "night";
    root.dataset["theme"] = next;
    try {
      localStorage.setItem("theme", next);
    } catch {
      // Storage can be switched off; the theme then lasts until the page closes.
    }
    label();
  });
  label();
}
