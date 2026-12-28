export const MAX_QUESTION_LENGTH = 1000;

export const DEMO_SCOPE = {
  company: 'Microsoft Corporation',
  yearsLabel: 'FY24 and FY25',
  notice:
    'Microsoft Corporation Forms 10-K for FY24 and FY25.',
};

export const COMPANY_OPTIONS = [
  { value: '', label: 'All companies' },
  { value: 'Microsoft Corporation', label: 'Microsoft Corporation' },
];

export const YEAR_OPTIONS = [
  { value: '', label: 'All years' },
  { value: '2024', label: 'FY24' },
  { value: '2025', label: 'FY25' },
];

export const EXAMPLE_QUESTIONS = [
  {
    id: 'fy25-revenue',
    label: 'FY25 revenue',
    prompt: 'What was Microsoft Corporation FY25 revenue?',
  },
  {
    id: 'margin-change',
    label: 'Margin change and reasons',
    prompt:
      'How did Microsoft Corporation operating margins change from FY24 to FY25, and what reasons were cited?',
  },
  {
    id: 'fy27-missing',
    label: 'FY27 out of scope',
    prompt: 'What was Microsoft Corporation FY27 revenue and operating margin?',
  },
];
