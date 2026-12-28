import { EXAMPLE_QUESTIONS } from '../lib/constants.js';

export function EmptyState({ onSelectExample }) {
  return (
    <section className="empty-state" aria-labelledby="empty-state-heading">
      <h2 id="empty-state-heading" className="empty-heading">
        Query the Microsoft Corporation Forms 10-K
      </h2>
      <p className="empty-description">
        Ask about financial performance or management commentary. Open a citation to verify the source.
      </p>

      <h3 className="examples-heading">Example questions</h3>
      <ul className="examples-list">
        {EXAMPLE_QUESTIONS.map((example) => (
          <li key={example.id} className="examples-item">
            <button
              type="button"
              className="example-button"
              onClick={() => onSelectExample(example.prompt)}
            >
              <span className="example-label">{example.label}</span>
              <span className="example-prompt">{example.prompt}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
