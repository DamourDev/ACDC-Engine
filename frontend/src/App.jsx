import React, { useState } from 'react';
import Papa from 'papaparse';
import './index.css';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const CHUNK = 500; // server default ACDC_MAX_BATCH_SIZE
const PAGE = 50;
const FIELDS = ['Gender', 'Education', 'EmploymentType', 'District', 'CreditScore', 'CoPayment_Days', 'Age',
  'Income', 'LoanAmount', 'YearsExperience', 'SeasonA_Transactions', 'SeasonB_Transactions',
  'SeasonC_Transactions', 'as_of_date'];
const COLUMNS = ['District', 'CreditScore', 'LoanAmount', 'decision', 'tier', 'p_default', 'p_churn', 'reasons',
  'model_version', 'model_status', 'as_of_date'];

// Send only contract fields; blanks are omitted so the API can detect thin files.
const toProfile = (row) => Object.fromEntries(
  FIELDS.filter((f) => row[f] !== null && row[f] !== undefined && row[f] !== '').map((f) => [f, row[f]])
);

const describeError = (detail) => (Array.isArray(detail)
  ? detail.map((d) => `${(d.loc || []).filter((x) => x !== 'body').join('.') || 'request'}: ${d.msg}`)
  : [String(detail || 'Request failed')]);

const merge = (input, result) => {
  const { error, row_index: _ignored, ...scored } = result;
  if (error) {
    return { ...input, decision: 'MANUAL_REVIEW', tier: null, p_default: null, p_churn: null,
      reasons: [error.code, ...describeError(error.details)] };
  }
  return { ...input, ...scored };
};

const show = (column, value) => {
  if (value === null || value === undefined || value === '') return '—';
  if (column === 'reasons') return value.join(', ');
  if (column === 'p_default' || column === 'p_churn') return `${(value * 100).toFixed(1)}%`;
  return String(value);
};

function App() {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [errors, setErrors] = useState([]);
  const [page, setPage] = useState(0);

  const processBatch = async (rows) => {
    setLoading(true);
    setErrors([]);
    try {
      const scored = [];
      for (let start = 0; start < rows.length; start += CHUNK) {
        const chunk = rows.slice(start, start + CHUNK);
        const response = await fetch(`${API_URL}/predict_batch`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(chunk.map(toProfile)),
        });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          setErrors(response.status === 422 ? describeError(body.detail) : [`API error ${response.status}`]);
          return;
        }
        const result = await response.json();
        chunk.forEach((row, idx) => scored.push(merge(row, result.results[idx])));
      }
      setData(scored);
      setPage(0);
    } catch (error) {
      console.error('Error connecting to API:', error);
      setErrors([`Cannot reach the ACDC-Engine API at ${API_URL}.`]);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;
    Papa.parse(file, {
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: (results) => processBatch(results.data),
    });
  };

  const exportCsv = () => {
    const rows = data.map((r) => ({ ...r, reasons: (r.reasons || []).join('; ') }));
    const fields = [...new Set(rows.flatMap((r) => Object.keys(r)))];
    const csv = Papa.unparse({ fields, data: rows }, { escapeFormulae: true });
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'acdc_results.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  const count = (test) => data.filter(test).length.toLocaleString();
  const pages = Math.max(1, Math.ceil(data.length / PAGE));

  return (
    <div className="dashboard">
      <header className="header">
        <h1>🌾 ACDC-Engine Dashboard</h1>
        <p>Proactive Portfolio-Risk Management & AI Scoring</p>
      </header>

      {errors.length > 0 && (
        <div className="glass-card" role="alert" style={{ padding: '1rem', marginBottom: '1rem' }}>
          <strong>Request rejected</strong>
          <ul>{errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </div>
      )}

      {!data.length && (
        <div className="glass-card upload-section">
          <div className="upload-box">
            <h2 style={{ marginBottom: '1rem' }}>Upload Loan Portfolio CSV</h2>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
              Upload your dataset to batch-score borrowers and build the manual review queue.
            </p>
            <input type="file" accept=".csv" onChange={handleFileUpload} id="csvUpload" style={{ display: 'none' }} />
            <label htmlFor="csvUpload" className="upload-btn">
              {loading ? <div className="loader"></div> : 'Select CSV File'}
            </label>
          </div>
        </div>
      )}

      {data.length > 0 && (
        <>
          <div className="kpi-grid">
            <div className="glass-card kpi-card">
              <div className="kpi-title">Total Loans</div>
              <div className="kpi-value">{data.length.toLocaleString()}</div>
            </div>
            <div className="glass-card kpi-card">
              <div className="kpi-title">RECOMMEND</div>
              <div className="kpi-value approved">{count((r) => r.decision === 'RECOMMEND')}</div>
            </div>
            <div className="glass-card kpi-card">
              <div className="kpi-title">MANUAL_REVIEW</div>
              <div className="kpi-value referred">{count((r) => r.decision === 'MANUAL_REVIEW')}</div>
            </div>
            <div className="glass-card kpi-card">
              <div className="kpi-title">Tier 3–4</div>
              <div className="kpi-value rejected">{count((r) => r.tier === 3 || r.tier === 4)}</div>
            </div>
          </div>

          <div className="glass-card" style={{ padding: '0', overflow: 'hidden' }}>
            <div style={{ padding: '1.5rem', borderBottom: '1px solid var(--glass-border)' }}>
              <h3>Scoring Results</h3>
              <button type="button" className="upload-btn" onClick={exportCsv}>Export CSV</button>{' '}
              <button type="button" className="upload-btn" onClick={() => setData([])}>New upload</button>
            </div>
            <div className="results-table-container">
              <table>
                <thead>
                  <tr>{COLUMNS.map((c) => <th key={c}>{c}</th>)}</tr>
                </thead>
                <tbody>
                  {data.slice(page * PAGE, (page + 1) * PAGE).map((row, i) => (
                    <tr key={page * PAGE + i}>
                      {COLUMNS.map((c) => (
                        <td key={c}>
                          {c === 'decision'
                            ? <span className={`badge ${row.decision === 'RECOMMEND' ? 'success' : 'warning'}`}>{row.decision}</span>
                            : show(c, row[c])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div style={{ padding: '1rem', textAlign: 'center', color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
              <button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
              {' '}Page {page + 1} of {pages}{' '}
              <button type="button" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default App;
