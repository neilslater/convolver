# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Report do
  let(:root) { Dir.mktmpdir('coverage-report') }
  let(:commands) { instance_double(NativeCoverage::Commands) }
  let(:output) { StringIO.new }
  let(:github) { instance_double(NativeCoverage::Github) }
  let(:context) do
    instance_double(NativeCoverage::Context, repository: 'example/repo', head: CoverageFixtures::HEAD,
                                             dirty: false, run: nil, attempt: nil, pr: nil, open_report: false)
  end

  before do
    allow(NativeCoverage::Context).to receive(:new).and_return(context)
    allow(NativeCoverage::Github).to receive(:new).and_return(github)
    allow(github).to receive_messages(runs: [coverage_run], get: coverage_run, jobs: [coverage_job],
                                      artifacts: [coverage_artifact], logs: checkout_log)
    allow(github).to receive(:download) { |_id, path| make_archive(path) }
  end

  after { FileUtils.remove_entry(root) }

  def make_archive(path)
    directory = File.join(root, 'fixture')
    FileUtils.mkdir_p(directory)
    write_coverage_report(directory)
    Zip::File.open(path, create: true) do |zip|
      Dir.children(directory).each { |name| zip.add(name, File.join(directory, name)) }
    end
  end

  def retrieve
    described_class.new(root, commands: commands, environment: {}, output: output).run
  end

  it 'retrieves into an isolated artifact directory without invoking a compiler', :aggregate_failures do
    expect(retrieve).to eq 0
    expect(File).to exist(File.join(root, 'coverage/ci/example/repo/10/attempt-1/30/index.html'))
    expect(output.string).to include('Tested checkout:', 'overall CI: success')
  end

  it 'preserves local native measurements', :aggregate_failures do
    FileUtils.mkdir_p(File.join(root, 'coverage/c'))
    File.write(File.join(root, 'coverage/c/summary.txt'), 'local measurement')

    expect(retrieve).to eq 0
    expect(File.read(File.join(root, 'coverage/c/summary.txt'))).to eq 'local measurement'
  end

  it 'returns a distinct unavailable status without downloading an older report', :aggregate_failures do
    allow(github).to receive(:runs).and_return([])

    expect(retrieve).to eq 2
    expect(github).not_to have_received(:download)
  end

  it 'warns that uncommitted work is outside the report', :aggregate_failures do
    allow(context).to receive(:dirty).and_return(true)

    expect(retrieve).to eq 0
    expect(output.string).to include('uncommitted changes')
  end

  it 'shows pending overall CI after the native job has finished', :aggregate_failures do
    allow(github).to receive(:get).and_return(coverage_run(conclusion: nil).merge('status' => 'in_progress'))

    expect(retrieve).to eq 0
    expect(output.string).to include('Native job: success; overall CI: in_progress')
  end

  it 'saves a historical report but does not certify HEAD', :aggregate_failures do
    allow(context).to receive(:head).and_return('c' * 40)

    expect(retrieve).to eq 2
    expect(output.string).to include('does not verify current HEAD', 'Report:')
  end

  it 'reports API errors instead of falling back to cached success', :aggregate_failures do
    allow(github).to receive(:runs).and_raise(NativeCoverage::Error, 'HTTP 403: Actions read permission required')

    expect(retrieve).to eq 1
    expect(output.string).to include('HTTP 403')
  end

  it 'does not fail successful retrieval when optional browser opening fails', :aggregate_failures do
    allow(context).to receive(:open_report).and_return(true)
    allow(commands).to receive(:capture).and_raise(NativeCoverage::Error, 'no browser')

    expect(retrieve).to eq 0
    expect(output.string).to include('could not open browser')
  end
end
