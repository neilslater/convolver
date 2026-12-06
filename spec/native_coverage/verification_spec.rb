# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Verification do
  let(:directory) { Dir.mktmpdir('coverage-verification') }
  let(:context) { instance_double(NativeCoverage::Context, repository: 'example/repo', head: CoverageFixtures::HEAD) }
  let(:selection) do
    instance_double(NativeCoverage::Selection, run: coverage_run, attempt: 1,
                                               job: coverage_job, artifact: coverage_artifact)
  end
  let(:manifest) { coverage_manifest }

  after { FileUtils.remove_entry(directory) }

  it 'verifies complete current reports against independent checkout logs' do
    write_coverage_report(directory)

    expect(described_class.new(selection, context, checkout_log).check(directory)).to be true
  end

  it 'keeps partial diagnostics without accepting their percentages' do
    manifest['complete'] = false
    manifest['stages']['test'] = 1
    write_coverage_report(directory, manifest)

    expect(described_class.new(selection, context, checkout_log).check(directory)).to be false
  end

  it 'rejects a report whose claimed checkout differs from job logs' do
    write_coverage_report(directory)

    expect { described_class.new(selection, context, checkout_log(CoverageFixtures::MERGE)).check(directory) }
      .to raise_error(NativeCoverage::Error, /Checkout identity/)
  end

  it 'rejects cross-attempt artifacts' do
    manifest['github']['run_attempt'] = '2'
    write_coverage_report(directory, manifest)

    expect { described_class.new(selection, context, checkout_log).check(directory) }
      .to raise_error(NativeCoverage::Error, %r{run/attempt})
  end

  it 'rejects a forged complete flag after failing tests' do
    manifest['stages']['test'] = 1
    write_coverage_report(directory, manifest)

    expect { described_class.new(selection, context, checkout_log).check(directory) }
      .to raise_error(NativeCoverage::Error, /unsuccessful stages/)
  end

  it 'rejects changed contents' do
    write_coverage_report(directory)
    File.write(File.join(directory, 'index.html'), 'changed')

    expect { described_class.new(selection, context, checkout_log).check(directory) }
      .to raise_error(NativeCoverage::Error, /changed report file/)
  end

  it 'rejects measurements made with modified tracked files' do
    manifest['dirty'] = true
    write_coverage_report(directory, manifest)

    expect { described_class.new(selection, context, checkout_log).check(directory) }
      .to raise_error(NativeCoverage::Error, /dirty checkout/)
  end

  it 'retains historical reports without certifying the current HEAD' do
    allow(context).to receive(:head).and_return('c' * 40)
    write_coverage_report(directory)

    expect(described_class.new(selection, context, checkout_log).check(directory)).to be false
  end

  it 'distinguishes PR head from the independently checked-out merge' do
    allow(selection).to receive(:run).and_return(coverage_run(event: 'pull_request'))
    prepare_pr_manifest
    write_coverage_report(directory, manifest)

    expect(described_class.new(selection, context, checkout_log(CoverageFixtures::MERGE)).check(directory)).to be true
  end

  it 'accepts a legacy exact-checkout report only with its artifact ID in the job upload log', :aggregate_failures do
    File.write(File.join(directory, 'index.html'), 'legacy')
    logs = "#{checkout_log}Artifact ID 30\n"

    expect(described_class.new(selection, context, logs).check(directory)).to be true
    expect(described_class.new(selection, context, checkout_log).check(directory)).to be false
  end

  def prepare_pr_manifest
    manifest['checkout_sha'] = CoverageFixtures::MERGE
    manifest['github']['event_name'] = 'pull_request'
    manifest['github']['pull_request'] = { 'number' => 1, 'head_sha' => CoverageFixtures::HEAD, 'base_sha' => 'c' * 40 }
  end
end
