# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Policy do
  it 'accepts the measured baseline and reports exact counts', :aggregate_failures do
    result = described_class.new(coverage_summary).result

    expect(result['passed']).to be true
    expect(result.dig('metrics', 'line', 'covered')).to eq 214
  end

  { line: [213, 217], branch: [117, 122], function: [25, 26] }.each do |metric, counts|
    it "rejects losing one covered #{metric}" do
      expect(described_class.new(coverage_summary(**{ metric => counts })).result['passed']).to be false
    end
  end

  it 'passes exact boundaries' do
    expect(described_class.new(coverage_summary(line: [197, 200], branch: [193, 200])).result['passed']).to be true
  end

  it 'rejects a just-below-floor value even when displayed rounding would pass' do
    expect(described_class.new(coverage_summary(line: [9849, 10_000])).result['passed']).to be false
  end

  it 'rejects a missing translation unit even if global totals appear healthy' do
    data = coverage_summary
    data['files'].pop

    expect { described_class.new(data) }.to raise_error(NativeCoverage::Error, /Missing native/)
  end

  it 'rejects global totals that disagree with the files' do
    data = coverage_summary.merge('line_covered' => 217)

    expect { described_class.new(data) }.to raise_error(NativeCoverage::Error, /inconsistent/)
  end

  [nil, -1, 2.5, '214', true].each do |count|
    it "rejects malformed counts #{count.inspect}" do
      expect { described_class.new(coverage_summary.merge('line_covered' => count)) }
        .to raise_error(NativeCoverage::Error, /Invalid/)
    end
  end

  it 'rejects unknown summary schemas' do
    expect { described_class.new(coverage_summary.merge('gcovr/summary_format_version' => '9.0')) }
      .to raise_error(NativeCoverage::Error, /schema/)
  end
end
