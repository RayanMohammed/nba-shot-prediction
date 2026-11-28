// Talking to the backend. In development it runs at http://127.0.0.1:8000;
// when deployed, VITE_API_URL is set to the backend's real address.
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

async function request(path, body) {
  const response = await fetch(API_URL + path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `The server answered ${response.status}`);
  }
  return response.json();
}

export const getOptions = () => request("/options");
export const getPrediction = (shot) => request("/predict", shot);
export const getHeatmap = (situation) => request("/heatmap", situation);
