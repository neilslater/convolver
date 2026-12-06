# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Selection do
  let(:github) { instance_double(NativeCoverage::Github) }
  let(:context) { instance_double(NativeCoverage::Context, head: CoverageFixtures::HEAD, run: nil, attempt: nil, pr: nil) }
  let(:selection) { described_class.new(github, context) }

  before do
    allow(github).to receive(:runs).with(CoverageFixtures::HEAD).and_return([coverage_run])
    allow(github).to receive(:get).with('actions/runs/10/attempts/1').and_return(coverage_run)
    allow(github).to receive(:jobs).with(10, 1).and_return([coverage_job])
    allow(github).to receive(:artifacts).with(10).and_return([coverage_artifact])
  end

  it 'selects coverage independently of the local branch name', :aggregate_failures do
    expect(selection.resolve).to be_nil
    expect(selection.artifact['id']).to eq 30
  end

  it 'does not fall back to an old successful run when the newest is pending', :aggregate_failures do
    allow(github).to receive_messages(runs: [coverage_run(id: 9), coverage_run],
                                      jobs: [coverage_job(status: 'in_progress', conclusion: nil)])

    expect(selection.resolve).to include('in_progress')
    expect(selection.run['id']).to eq 10
  end

  it 'does not let an unrelated successful job establish coverage' do
    allow(github).to receive(:jobs).and_return([coverage_job.merge('name' => 'Ruby 3.4')])

    expect(selection.resolve).to include('No Native coverage job')
  end

  it 'keeps a failed overall run when native coverage succeeded' do
    allow(github).to receive(:get).and_return(coverage_run(conclusion: 'failure'))

    expect(selection.resolve).to be_nil
  end

  it 'reports missing artifacts' do
    allow(github).to receive(:artifacts).and_return([])

    expect(selection.resolve).to include('absent')
  end

  it 'reports expired artifacts without substitution' do
    allow(github).to receive(:artifacts).and_return([coverage_artifact.merge('expired' => true)])

    expect(selection.resolve).to include('expired')
  end

  it 'reports an unmeasured HEAD' do
    allow(github).to receive(:runs).and_return([])

    expect(selection.resolve).to include('No CI run for HEAD')
  end

  it 'requires a choice between multiple PR contexts' do
    runs = [1, 2].map do |number|
      coverage_run(event: 'pull_request').merge('pull_requests' => [{ 'number' => number }])
    end
    allow(github).to receive(:runs).and_return(runs)

    expect { selection.resolve }.to raise_error(NativeCoverage::Error, /Multiple PR contexts/)
  end

  it 'does not retrieve a previous attempt when only other jobs were rerun' do
    allow(github).to receive(:runs).and_return([coverage_run(attempt: 2)])
    allow(github).to receive(:get).with('actions/runs/10/attempts/2').and_return(coverage_run(attempt: 2))
    allow(github).to receive(:jobs).with(10, 2).and_return([])

    expect(selection.resolve).to include('earlier ATTEMPT explicitly')
  end
end
