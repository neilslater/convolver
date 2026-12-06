# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Context do
  let(:commands) { instance_double(NativeCoverage::Commands) }

  before do
    allow(commands).to receive(:capture).with('git', 'rev-parse', 'HEAD').and_return(CoverageFixtures::HEAD)
    allow(commands).to receive(:capture).with('git', 'status', '--porcelain').and_return('')
    allow(commands).to receive(:optional).with('git', 'symbolic-ref', '--short', 'HEAD').and_return(nil)
    allow(commands).to receive(:capture).with('git', 'remote', 'get-url', 'origin')
                                        .and_return('git@github.com-personal:example/repo.git')
  end

  it 'supports detached HEAD and GitHub SSH aliases' do
    expect(described_class.new(commands, {}).repository).to eq 'example/repo'
  end

  it 'records uncommitted work separately from measured HEAD' do
    allow(commands).to receive(:capture).with('git', 'status', '--porcelain').and_return('?? new.rb')

    expect(described_class.new(commands, {}).dirty).to be true
  end

  [{ 'RUN' => '1; echo bad' }, { 'ATTEMPT' => '1' }, { 'RUN' => '1', 'PR' => '2' },
   { 'REPO' => '../escape' }, { 'OPEN' => 'yes' }].each do |options|
    it "rejects invalid options #{options}" do
      expect { described_class.new(commands, options) }.to raise_error(NativeCoverage::Error)
    end
  end
end
