import { useState } from 'react';
import { COMPANY_OPTIONS, DEMO_SCOPE, YEAR_OPTIONS } from '../lib/constants.js';

export function Header({
  company,
  year,
  onCompanyChange,
  onYearChange,
  canReset,
  onReset,
}) {
  const [confirmingReset, setConfirmingReset] = useState(false);

  const handleConfirmReset = () => {
    setConfirmingReset(false);
    onReset();
  };

  return (
    <header className="site-header">
      <div className="header-bar">
        <div className="brand-group">
          <h1 className="site-title">Annual Report Desk</h1>
        </div>

        <div className="header-controls" role="group" aria-label="Search scope filters">
          <div className="filter-field">
            <label className="filter-label" htmlFor="company-filter">
              Company
            </label>
            <select
              id="company-filter"
              name="company"
              className="filter-select"
              value={company}
              onChange={(event) => onCompanyChange(event.target.value)}
            >
              {COMPANY_OPTIONS.map((option) => (
                <option key={option.value || 'all'} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>

          <div className="filter-field">
            <label className="filter-label" htmlFor="year-filter">
              Year
            </label>
            <select
              id="year-filter"
              name="year"
              className="filter-select"
              value={year}
              onChange={(event) => onYearChange(event.target.value)}
            >
              {YEAR_OPTIONS.map((option) => (
                <option key={option.value || 'all'} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>

          {canReset ? (
            <div className="reset-group">
              {confirmingReset ? (
                <>
                  <span className="reset-prompt">Clear thread?</span>
                  <button
                    type="button"
                    className="text-button text-button-danger"
                    onClick={handleConfirmReset}
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => setConfirmingReset(false)}
                  >
                    Cancel
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setConfirmingReset(true)}
                >
                  Clear thread
                </button>
              )}
            </div>
          ) : null}
        </div>
      </div>

      <div className="scope-strip" role="note" aria-label="Filing dataset scope">
        <span className="scope-badge">10-K</span>
        <p className="scope-text">{DEMO_SCOPE.notice}</p>
      </div>
    </header>
  );
}
