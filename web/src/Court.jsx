// The half court, drawn in SVG. Everything is measured in feet: the drawing area runs from -25 to 25 across
// and 0 (baseline, at the top) to 47 (half court) down, so 1 unit = 1 foot.
//
// The model's x is positive on the data's "Left" side. Seen from half court looking at the hoop, the
// shooter's left is the left of the screen, so the screen's x is the model's x flipped: screenX = -x.

const HOOP_Y = 5.25;
const THREE_RADIUS = 23.75;
const CORNER_X = 22;
const CORNER_END_Y = HOOP_Y + Math.sqrt(THREE_RADIUS ** 2 - CORNER_X ** 2); // where the arc meets the corner lines

// shot-chart colors: cold blue -> maple (about league average) -> hot red
const COLD = [47, 93, 158];
const MID = [233, 211, 174];
const HOT = [184, 50, 42];
export const COLOR_LOW = 0.25;  // probability shown fully blue
export const COLOR_HIGH = 0.65; // probability shown fully red

export function heatColor(p) {
  const t = Math.min(1, Math.max(0, (p - COLOR_LOW) / (COLOR_HIGH - COLOR_LOW))); // 0..1
  const [from, to, s] = t < 0.5 ? [COLD, MID, t * 2] : [MID, HOT, (t - 0.5) * 2];
  const mix = from.map((c, i) => Math.round(c + (to[i] - c) * s));
  return `rgb(${mix.join(",")})`;
}

function CourtLines() {
  // a few lines are easiest as SVG "paths": M = move to, L = line to, A = arc (radius, radius, 0, flags, end point)
  return (
    <g className="court-lines">
      <rect x={-25} y={0} width={50} height={47} />
      <rect x={-8} y={0} width={16} height={19} />
      <path d={`M -6 19 A 6 6 0 0 0 6 19`} />
      <path d={`M -6 19 A 6 6 0 0 1 6 19`} strokeDasharray="0.8 0.8" />
      <line x1={-3} y1={4} x2={3} y2={4} />
      <circle cx={0} cy={HOOP_Y} r={0.75} />
      <path d={`M -4 4 L -4 ${HOOP_Y} A 4 4 0 0 0 4 ${HOOP_Y} L 4 4`} />
      <path d={`M -${CORNER_X} 0 L -${CORNER_X} ${CORNER_END_Y}
                A ${THREE_RADIUS} ${THREE_RADIUS} 0 0 0 ${CORNER_X} ${CORNER_END_Y} L ${CORNER_X} 0`} />
      <path d={`M -6 47 A 6 6 0 0 1 6 47`} />
    </g>
  );
}

export default function Court({ shot, onPick, heatmap, allowedSquares, squareFt, shotLabel, noShotZone }) {
  function handleClick(event) {
    // turn the click position on screen into feet on the court
    const svg = event.currentTarget;
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const feet = point.matrixTransform(svg.getScreenCTM().inverse());
    onPick({ x: clamp(-feet.x, -25, 25), y: clamp(feet.y, 0, 47) });
  }

  function handleKey(event) {
    // arrow keys move the shot one foot at a time (so the court works without a mouse)
    const moves = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    onPick({ x: clamp(shot.x + move[0], -25, 25), y: clamp(shot.y + move[1], 0, 47) });
  }

  return (
    <svg
      className="court"
      viewBox="-25.5 -0.5 51 48"
      onClick={handleClick}
      onKeyDown={handleKey}
      tabIndex={0}
      role="img"
      aria-label={`Basketball half court. Shot placed ${Math.abs(shot.x).toFixed(0)} feet ${shot.x >= 0 ? "left" : "right"} of center and ${shot.y.toFixed(0)} feet from the baseline. Click or use the arrow keys to move it.`}
    >
      <defs>
        {/* keeps the heatmap and shading inside the court lines */}
        <clipPath id="court-edge">
          <rect x={-25} y={0} width={50} height={47} />
        </clipPath>
      </defs>
      <rect className="floor" x={-25} y={0} width={50} height={47} />
      {heatmap && (
        <g className="heat" clipPath="url(#court-edge)">
          {heatmap.map((cell) => (
            // each cell covers the foot from (x, y) to (x+1, y+1), lined up with the allowed-spot squares
            <rect key={`${cell.x},${cell.y}`} x={-cell.x - 1} y={cell.y} width={1.02} height={1.02}
                  fill={heatColor(cell.p)} />
          ))}
        </g>
      )}
      {noShotZone && (
        // behind the backboard: lightly shaded, with a pop-up explaining why
        <rect className="no-shot-zone" x={-noShotZone.half_width} y={0}
              width={noShotZone.half_width * 2} height={noShotZone.max_y}>
          <title>No shots from behind the backboard</title>
        </rect>
      )}
      <CourtLines />
      {allowedSquares && (
        // shade the squares this shot type is (almost) never taken from; <title> is the browser's built-in pop-up
        <g className="rare-spots" clipPath="url(#court-edge)">
          <title>{`Real shots of this type (${shotLabel.toLowerCase()}) are almost never taken from the shaded spots`}</title>
          {rareSquares(allowedSquares, squareFt).map(([x, y]) => (
            // a square covering x..x+size in the data's x is -x-size..-x on screen (screenX = -x)
            <rect key={`${x},${y}`} x={-x - squareFt} y={y} width={squareFt} height={squareFt} />
          ))}
        </g>
      )}
      <circle className="shot-marker" cx={-shot.x} cy={shot.y} r={0.9} />
    </svg>
  );
}

// every square of the half court that isn't in the allowed set
function rareSquares(allowedSquares, size) {
  const squares = [];
  for (let x = -26; x < 26; x += size) {
    for (let y = 0; y < 48; y += size) {
      if (!allowedSquares.has(`${x},${y}`)) squares.push([x, y]);
    }
  }
  return squares;
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}
