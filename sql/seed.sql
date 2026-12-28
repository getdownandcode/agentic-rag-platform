INSERT INTO financials (
    company,
    year,
    revenue,
    operating_profit,
    currency,
    unit,
    source_url,
    source_page
) VALUES
    (
        'Microsoft Corporation',
        2024,
        245122,
        109433,
        'USD',
        'million',
        'https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56',
        56
    ),
    (
        'Microsoft Corporation',
        2025,
        281724,
        128528,
        'USD',
        'million',
        'https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49',
        49
    )
ON CONFLICT (company, year) DO NOTHING;
