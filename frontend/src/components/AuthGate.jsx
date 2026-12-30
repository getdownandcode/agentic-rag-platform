import { useEffect, useState } from 'react';
import { authLogin, authRegister } from '../lib/api.js';

export function AuthGate({ allowRegistration = true, initialError = '', onAuthenticated }) {
  const [mode, setMode] = useState('signin');
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState(initialError);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const isRegister = allowRegistration && mode === 'register';

  useEffect(() => {
    if (!allowRegistration && mode === 'register') {
      setMode('signin');
    }
  }, [allowRegistration, mode]);

  useEffect(() => {
    setError(initialError);
  }, [initialError]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setError('Enter your email address.');
      return;
    }
    if (isRegister && password.length < 8) {
      setError('Password must be at least 8 characters.');
      return;
    }
    if (!password) {
      setError('Enter your password.');
      return;
    }

    setError('');
    setIsSubmitting(true);
    try {
      const result = isRegister
        ? await authRegister({ email: trimmedEmail, password, display_name: displayName })
        : await authLogin({ email: trimmedEmail, password });
      if (result?.user) {
        setPassword('');
        onAuthenticated(result.user);
      } else {
        setError('Authentication succeeded without a user profile.');
      }
    } catch (err) {
      setError(err?.message || (isRegister ? 'Unable to create account.' : 'Unable to sign in.'));
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="auth-gate-shell">
      <main className="auth-gate-card" aria-labelledby="auth-gate-title">
        <div className="auth-gate-brand">
          <span className="brand-mark" aria-hidden="true">
            <span />
          </span>
          <span className="site-title">Agentic RAG Platform</span>
        </div>

        <h1 id="auth-gate-title" className="auth-gate-title">
          {isRegister ? 'Create account' : 'Sign in'}
        </h1>
        <p className="auth-gate-subtitle">
          {isRegister
            ? 'Create a private account with your own document workspaces and chat history.'
            : 'Sign in to access your private document workspaces and saved conversations.'}
        </p>

        <form className="auth-gate-form" onSubmit={handleSubmit} noValidate>
          {isRegister ? (
            <div className="auth-field">
              <label htmlFor="auth-display-name" className="auth-label">
                Display name
              </label>
              <input
                id="auth-display-name"
                type="text"
                className="kumo-input"
                autoComplete="name"
                placeholder="Alex Morgan"
                maxLength={120}
                value={displayName}
                onChange={(event) => setDisplayName(event.target.value)}
                disabled={isSubmitting}
              />
            </div>
          ) : null}

          <div className="auth-field">
            <label htmlFor="auth-email" className="auth-label">
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              className="kumo-input"
              autoComplete="email"
              placeholder="you@example.com"
              maxLength={254}
              required
              value={email}
              onChange={(event) => {
                setEmail(event.target.value);
                if (error) setError('');
              }}
              disabled={isSubmitting}
            />
          </div>

          <div className="auth-field">
            <label htmlFor="auth-password" className="auth-label">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              className="kumo-input"
              autoComplete={isRegister ? 'new-password' : 'current-password'}
              placeholder={isRegister ? 'At least 8 characters' : 'Enter password'}
              minLength={isRegister ? 8 : 1}
              maxLength={256}
              required
              value={password}
              onChange={(event) => {
                setPassword(event.target.value);
                if (error) setError('');
              }}
              disabled={isSubmitting}
            />
          </div>

          {error ? (
            <p className="auth-error" role="alert">
              {error}
            </p>
          ) : null}

          <button
            type="submit"
            className="kumo-btn kumo-btn-primary auth-submit-btn"
            disabled={isSubmitting}
          >
            {isSubmitting
              ? isRegister
                ? 'Creating account…'
                : 'Signing in…'
              : isRegister
                ? 'Create account'
                : 'Sign in'}
          </button>
        </form>

        {allowRegistration ? (
          <div className="auth-switch">
            <span>{isRegister ? 'Already have an account?' : 'Need an account?'}</span>
            <button
              type="button"
              className="inline-link-btn"
              disabled={isSubmitting}
              onClick={() => {
                setMode(isRegister ? 'signin' : 'register');
                setError('');
              }}
            >
              {isRegister ? 'Sign in' : 'Create account'}
            </button>
          </div>
        ) : null}
      </main>
    </div>
  );
}
