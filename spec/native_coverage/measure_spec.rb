# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Measure do
  let(:root) { Dir.mktmpdir('coverage-measure') }
  let(:commands) { instance_double(NativeCoverage::Commands) }
  let(:stages) { { 'build' => 0, 'test' => 0, 'report' => 0 } }
  let(:summary) { coverage_summary }
  let(:measurement) { described_class.new(root, commands: commands, environment: {}) }

  before do
    identity = instance_double(NativeCoverage::Identity, data: { 'checkout_sha' => CoverageFixtures::HEAD },
                                                         tools: { 'compiler' => 'gcc 15', 'gcovr' => 'gcovr 7.2' })
    allow(NativeCoverage::Identity).to receive(:new).and_return(identity)
    allow(commands).to receive(:run) do |_arguments, log:, **_options|
      name = File.basename(log, '.log')
      File.write(log, "#{name} output")
      write_outputs if name == 'report'
      stages.fetch(name)
    end
    allow(measurement).to receive(:puts)
  end

  after { FileUtils.remove_entry(root) }

  def saved_manifest
    JSON.parse(File.read(File.join(root, 'coverage/c/manifest.json')))
  end

  def write_outputs
    described_class::REPORT_FILES.each { |name| File.write(File.join(root, 'coverage/c', name), 'report') }
    File.write(File.join(root, 'coverage/c/summary.json'), JSON.generate(summary))
  end

  it 'persists complete reports after successful stages', :aggregate_failures do
    measurement.run

    expect(measurement.success?).to be true
    expect(saved_manifest['complete']).to be true
  end

  it 'still generates diagnostics when tests fail, without accepting partial coverage', :aggregate_failures do
    stages['test'] = 1
    measurement.run

    expect(saved_manifest['stages']).to eq stages
    expect(saved_manifest['complete']).to be false
    expect(measurement.success?).to be false
  end

  it 'does not run tests or gcovr after a failed build', :aggregate_failures do
    stages['build'] = 1
    measurement.run

    expect(saved_manifest['stages']).to eq('build' => 1)
    expect(measurement.success?).to be false
  end

  it 'keeps complete data when the coverage floor fails', :aggregate_failures do
    summary.replace(coverage_summary(line: [213, 217]))
    measurement.run

    expect(saved_manifest['complete']).to be true
    expect(measurement.success?).to be false
    expect(File.read(File.join(root, 'coverage/c/status.txt'))).to include('FAIL')
  end

  it 'removes stale reports before a new build failure' do
    FileUtils.mkdir_p(File.join(root, 'coverage/c'))
    File.write(File.join(root, 'coverage/c/index.html'), 'old success')
    stages['build'] = 1
    measurement.run

    expect(File).not_to exist(File.join(root, 'coverage/c/index.html'))
  end

  it 'preserves the report-generation failure status', :aggregate_failures do
    stages['report'] = 64
    measurement.run

    expect(saved_manifest.dig('stages', 'report')).to eq 64
    expect(measurement.success?).to be false
  end

  it 'still writes a manifest when generated counts are invalid', :aggregate_failures do
    summary['files'] = []
    measurement.run

    expect(saved_manifest['error']).to include('Missing native source')
    expect(measurement.success?).to be false
  end

  it 'rejects successful gcovr exits with missing output files', :aggregate_failures do
    allow(self).to receive(:write_outputs)
    measurement.run

    expect(saved_manifest['error']).to include('Missing report outputs')
    expect(measurement.success?).to be false
  end
end
