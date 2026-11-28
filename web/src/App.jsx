// The whole page: the court on one side, the result and the settings on the other.
// Every time a setting or the shot spot changes, it asks the backend for a new prediction.
import { useEffect, useState } from "react";
import Court, { COLOR_HIGH, COLOR_LOW, heatColor } from "./Court.jsx";
import { getHeatmap, getOptions, getPrediction } from "./api.js";

const REPO_URL = "https://github.com/RayanMohammed/nba-shot-prediction";

// what each shot family is called on screen
const FAMILY_LABELS = {
  jumper: "Jump shot",
  "pull-up": "Pull-up",
  "step-back": "Step-back",
  "turnaround/fadeaway": "Turnaround or fadeaway",
  floater: "Floater",
  hook: "Hook shot",
  layup: "Layup",
  dunk: "Dunk",
  "tip/putback": "Tip-in or putback",
};

export default function App() {
  const [options, setOptions] = useState(null);           // players, teams, families from the backend
  const [shot, setShot] = useState({ x: 0, y: 28 });      // start at the top of the key
  const [situation, setSituation] = useState({
    family: "jumper", quarter: 1, seconds_left: 360, home: true, shooter_id: null, opponent: null,
  });
  const [result, setResult] = useState(null);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [heatmap, setHeatmap] = useState(null);
  const [error, setError] = useState(null);

  // load the dropdown options once, when the page opens
  useEffect(() => {
    getOptions().then(setOptions).catch(() => setError(
      "Can't reach the model server. Start it from the project folder with: uvicorn app.api:app --reload"));
  }, []);

  // new prediction whenever the spot or any setting changes
  useEffect(() => {
    if (!options) return;
    getPrediction({ ...shot, ...situation }).then((r) => { setResult(r); setError(null); })
      .catch((e) => setError(e.message));
  }, [options, shot, situation]);

  // new heatmap whenever a setting changes (the spot doesn't matter for it)
  useEffect(() => {
    if (!options || !showHeatmap) return;
    getHeatmap(situation).then((h) => setHeatmap(h.cells)).catch((e) => setError(e.message));
  }, [options, situation, showHeatmap]);

  function update(field, value) {
    setSituation({ ...situation, [field]: value });
  }

  // the 2 ft squares this shot type is really taken from (a Set of "x,y" keys); undefined = anywhere
  const spotList = options?.spots?.[situation.family];
  const allowedSquares = spotList ? new Set(spotList) : undefined;
  const shotLabel = FAMILY_LABELS[situation.family] || situation.family;

  const shooterName = options?.players.find((p) => p.id === situation.shooter_id)?.name;
  const teamName = options?.teams.find((t) => t.id === situation.opponent)?.name;

  return (
    <main className="page">
      <header className="masthead">
        <h1>Shot Odds</h1>
        <p>Click anywhere on the court to see how often that shot goes in.</p>
      </header>

      <section className="court-area">
        <Court shot={shot} onPick={setShot} heatmap={showHeatmap ? heatmap : null} allowedSquares={allowedSquares}
               squareFt={options?.square_ft} shotLabel={shotLabel} noShotZone={options?.behind_board} />
        <label className="toggle">
          <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
          Color the court by make chance
        </label>
        {showHeatmap && <Legend />}
      </section>

      <section className="panel" aria-live="polite">
        {error && <p className="error">{error}</p>}
        {result?.rare_spot && (
          <div className="result">
            <p className="odds odds-out">Not from here</p>
            <p className="odds-caption">Almost nobody takes a {shotLabel.toLowerCase()} from this spot.</p>
            <p className="shot-facts">
              Since 2012–13 there were fewer than {options.min_shots} from here, so the model has nothing to go on.
              Pick a spot outside the shaded area, or another shot type.
            </p>
          </div>
        )}
        {result?.behind_board && (
          <div className="result">
            <p className="odds odds-out">Behind the board</p>
            <p className="odds-caption">You can't shoot through the backboard.</p>
            <p className="shot-facts">Pick a spot in front of it.</p>
          </div>
        )}
        {result && !result.rare_spot && !result.behind_board && (
          <div className="result">
            <p className="odds">{Math.round(result.probability * 100)}%</p>
            <p className="odds-caption">
              {describeShooter(shooterName, teamName)}
              {shooterName && ` ${describeEvidence(shooterName, result.shooter_shots, result.shot_category)}`}
              {result.model !== "main" && ` An average player would make it ${Math.round(result.average_player_probability * 100)}%.`}
            </p>
            <p className="shot-facts">
              {result.points === 3 ? "Three-pointer" : "Two-pointer"} from {result.distance_ft} ft,{" "}
              {describeZone(result.zone)}. Worth {result.expected_points.toFixed(2)} points on average.
            </p>
          </div>
        )}

        {options && (
          <form className="settings" onSubmit={(e) => e.preventDefault()}>
            <label>
              Shot type
              <select value={situation.family} onChange={(e) => update("family", e.target.value)}>
                {options.families.map((f) => <option key={f} value={f}>{FAMILY_LABELS[f] || f}</option>)}
              </select>
            </label>

            <label>
              Shooter
              <input
                list="players"
                placeholder="Any player"
                defaultValue=""
                onChange={(e) => {
                  const match = options.players.find((p) => p.name === e.target.value);
                  update("shooter_id", match ? match.id : null);
                }}
              />
              <datalist id="players">
                {options.players.map((p) => <option key={p.id} value={p.name} />)}
              </datalist>
            </label>

            <label>
              Defense
              <select value={situation.opponent || ""} onChange={(e) => update("opponent", e.target.value || null)}>
                <option value="">Average defense</option>
                {options.teams.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
              </select>
            </label>

            <fieldset>
              <legend>Quarter</legend>
              <div className="segmented">
                {[1, 2, 3, 4, 5].map((q) => (
                  <button key={q} type="button" aria-pressed={situation.quarter === q}
                          onClick={() => update("quarter", q)}>
                    {q === 5 ? "OT" : q}
                  </button>
                ))}
              </div>
            </fieldset>

            <label>
              Time left in the quarter: {formatClock(situation.seconds_left)}
              <input type="range" min={0} max={situation.quarter === 5 ? 300 : 720} step={1}
                     value={Math.min(situation.seconds_left, situation.quarter === 5 ? 300 : 720)}
                     onChange={(e) => update("seconds_left", Number(e.target.value))} />
            </label>

          </form>
        )}

        <footer className="notes">
          <p>
            A gradient-boosting model trained on 1.7 million NBA shots (2012–13 to 2021–22) and calibrated on
            2022–23. Tested on the 2023–24 season, which it never saw: it predicted a 47.4% make rate against 47.5% actual.
            The play-by-play's shot-type labels drift over the years, so each shot type also gets a small
            correction learned from the latest season.
            {options?.as_of && ` Shooter and defense ratings are as of ${options.as_of}.`}
          </p>
          <p><a href={REPO_URL}>How it was built</a></p>
        </footer>
      </section>
    </main>
  );
}

function Legend() {
  const steps = [0, 0.25, 0.5, 0.75, 1].map((t) => COLOR_LOW + t * (COLOR_HIGH - COLOR_LOW));
  return (
    <div className="legend" aria-hidden="true">
      <span>{Math.round(COLOR_LOW * 100)}% or less</span>
      <div className="legend-bar" style={{ background: `linear-gradient(to right, ${steps.map(heatColor).join(", ")})` }} />
      <span>{Math.round(COLOR_HIGH * 100)}% or more</span>
    </div>
  );
}

function describeShooter(shooter, team) {
  if (shooter && team) return `${shooter} against the ${team}.`;
  if (shooter) return `${shooter} against an average defense.`;
  if (team) return `An average player against the ${team}.`;
  return "An average player against an average defense.";
}

// how much of the shooter's own history the rating rests on; few shots = it stays close to average
function describeEvidence(name, shots, category) {
  const kind = { rim: "shots at the rim", two: "other twos", three: "threes" }[category];
  const firstName = name.split(" ")[0];
  if (shots < 300) return `${firstName} has only taken ${shots} ${kind} since 2012–13, so his rating stays close to average.`;
  return `Based on his ${shots.toLocaleString()} ${kind} since 2012–13.`;
}

function describeZone(zone) {
  const names = {
    "Restricted Area": "at the rim",
    "In The Paint (Non-RA)": "in the paint",
    "Mid-Range": "in the mid-range",
    "Left Corner 3": "in the left corner",
    "Right Corner 3": "in the right corner",
    "Above the Break 3": "above the break",
  };
  return names[zone] || zone;
}

function formatClock(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
