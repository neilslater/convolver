# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Github do
  let(:commands) { instance_double(NativeCoverage::Commands) }
  let(:github) { described_class.new('example/repo', commands) }

  def stub_run_pages
    allow(commands).to receive(:capture).with('gh', 'api', '--method', 'GET',
                                              'repos/example/repo/actions/workflows/ci.yml')
                                        .and_return('{"id":9}')
    allow(commands).to receive(:capture)
      .with('gh', 'api', '--method', 'GET', '--paginate', '--slurp',
            "repos/example/repo/actions/workflows/9/runs?head_sha=#{CoverageFixtures::HEAD}&per_page=100")
      .and_return('[{"workflow_runs":[{"id":10}]},{"workflow_runs":[{"id":11}]}]')
  end

  it 'uses explicit GET with pagination when querying filtered runs' do
    stub_run_pages
    expect(github.runs(CoverageFixtures::HEAD)).to eq([{ 'id' => 10 }, { 'id' => 11 }])
  end

  it 'refuses incomplete selection at GitHub search limits' do
    allow(commands).to receive(:capture).and_return('[{"total_count":1000,"workflow_runs":[]}]')

    expect { github.list('actions/runs', 'workflow_runs') }.to raise_error(NativeCoverage::Error, /search limit/)
  end

  it 'rejects malformed API responses' do
    allow(commands).to receive(:capture).and_return('<html>gateway error</html>')

    expect { github.get('actions/runs/10') }.to raise_error(NativeCoverage::Error, /Invalid GitHub response/)
  end
end
