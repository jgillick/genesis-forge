import { CrossIcon } from "../shared/CrossIcon";
import { fromHex, toHex } from "./colors";

/** The gray a new color starts as: red, green, blue and alpha, from 0 to 1 */
const NEW_COLOR = [0.6, 0.6, 0.6, 1];

/** The colors of a group of objects, with buttons to add and remove them. */
export function ObjectColors({ colors, onChange }: { colors: number[][]; onChange: (colors: number[][]) => void }) {
  return (
    <div className="object-colors">
      {colors.map((color, index) => (
        <span key={index} className="object-color">
          <input
            type="color"
            value={toHex(color)}
            aria-label={`Color ${index + 1}`}
            onChange={(event) => {
              const alpha = color[3] ?? 1;
              const newColor = fromHex(event.target.value, alpha);
              onChange(colors.map((other, otherIndex) => (otherIndex === index ? newColor : other)));
            }}
          />
          <button
            className="icon-button"
            aria-label={`Remove color ${index + 1}`}
            title="Remove this color"
            onClick={() => onChange(colors.filter((_, otherIndex) => otherIndex !== index))}
          >
            <CrossIcon />
          </button>
        </span>
      ))}
      <button className="button secondary" onClick={() => onChange([...colors, NEW_COLOR])}>
        + Add a color
      </button>
    </div>
  );
}
