INSERT INTO financials (company, year, revenue, operating_profit, currency, unit) VALUES
    ('Northstar Components', 2024, 1000, 180, 'INR', 'crore'),
    ('Northstar Components', 2025, 1200, 252, 'INR', 'crore')
ON CONFLICT (company, year) DO NOTHING;
