const SVG = "http://www.w3.org/2000/svg";

export function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  text = "",
  className = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function svg(tag: string, attributes: Record<string, string | number>, text = ""): SVGElement {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  node.textContent = text;
  return node;
}

export const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

/** A thin bar, filled to `value` (0 to 1). */
export function bar(value: number, kind = ""): HTMLElement {
  const holder = element("span", "", "holder");
  const fill = element("span", "", `bar ${kind}`.trim());
  fill.style.width = percent(value);
  holder.append(fill);
  return holder;
}
