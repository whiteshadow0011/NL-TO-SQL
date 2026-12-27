import { useState } from "react";
import axios from "axios";

function App() {
  const [question, setQuestion] = useState("");
  const [sql, setSql] = useState("");
  const [results, setResults] = useState([]);
  const [rowCount, setRowCount] = useState(0);
  const [corrected, setCorrected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setError("");
    setSql("");
    setResults([]);
    setRowCount(0);
    setCorrected(false);

    try {
      const response = await axios.post(
        "http://localhost:5000/api/query/execute",
        { question }
      );

      setSql(response.data.sql);
      setResults(response.data.results || []);
      setRowCount(response.data.rowCount || 0);
      setCorrected(response.data.corrected || false);

    } catch (err) {
      setError(
        err.response?.data?.error ||
        err.response?.data?.message ||
        err.response?.data?.detail ||
        err.message ||
        "Something went wrong"
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-white">
      <nav className="border-b border-slate-800 px-8 py-5">
        <h1 className="text-xl font-bold">
          NL-to-SQL Assistant
        </h1>
      </nav>

      <main className="mx-auto max-w-5xl px-6 py-16">
        <div className="mb-10 text-center">
          <h2 className="text-4xl font-bold">
            Talk to your database
          </h2>
          <p className="mt-3 text-slate-400">
            Ask questions in natural language and get SQL queries.
          </p>
        </div>

        <div className="rounded-xl border border-slate-700 bg-slate-900 p-6">
          <label className="mb-3 block text-sm font-medium">
            Enter your question
          </label>

          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Example: Show all customers from Pune"
            className="min-h-32 w-full resize-y rounded-lg border border-slate-700 bg-slate-950 p-4 text-white outline-none focus:border-blue-500"
          />

          <div className="mt-4 flex justify-end">
            <button
              onClick={handleSubmit}
              disabled={!question.trim() || loading}
              className="rounded-lg bg-blue-600 px-6 py-3 font-medium hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? "Processing..." : "Generate & Execute"}
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-6 rounded-lg border border-red-800 bg-red-950 p-4 text-red-300">
            {error}
          </div>
        )}

        {sql && (
          <div className="mt-8 grid gap-6 md:grid-cols-2">
            <div className="rounded-xl border border-slate-700 bg-slate-900 p-6">
              <div className="mb-4 flex items-center justify-between gap-2">
                <h3 className="font-semibold">Generated SQL</h3>

                {corrected && (
                  <span className="rounded-full bg-blue-900 px-3 py-1 text-xs text-blue-300">
                    Auto-corrected
                  </span>
                )}
              </div>

              <pre className="overflow-x-auto whitespace-pre-wrap text-sm text-green-400">
                {sql}
              </pre>
            </div>

            <div className="rounded-xl border border-slate-700 bg-slate-900 p-6">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="font-semibold">Query Results</h3>
                <span className="text-sm text-slate-400">
                  {rowCount} rows
                </span>
              </div>

              {results.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead>
                      <tr className="border-b border-slate-700">
                        {Object.keys(results[0]).map((column) => (
                          <th key={column} className="p-2 text-slate-400">
                            {column}
                          </th>
                        ))}
                      </tr>
                    </thead>

                    <tbody>
                      {results.map((row, index) => (
                        <tr key={index} className="border-b border-slate-800">
                          {Object.values(row).map((value, i) => (
                            <td key={i} className="p-2">
                              {value === null ? "NULL" : String(value)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-sm text-slate-500">
                  Query executed successfully, but returned no rows.
                </p>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
