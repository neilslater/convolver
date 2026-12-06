# frozen_string_literal: true

require 'helpers'
require 'tmpdir'
require 'stringio'
require_relative '../../tasks/support/native_coverage/measure'
require_relative '../../tasks/support/native_coverage/report'

module CoverageFixtures
  HEAD = 'a' * 40
  MERGE = 'b' * 40

  def coverage_summary(line: [214, 217], branch: [118, 122], function: [26, 26])
    totals = { 'line' => line, 'branch' => branch, 'function' => function }
    data = { 'gcovr/summary_format_version' => '0.6', 'files' => coverage_files(totals) }
    totals.each { |name, pair| data.merge!("#{name}_covered" => pair.first, "#{name}_total" => pair.last) }
    data
  end

  def coverage_files(totals)
    NativeCoverage::Policy::FILES.each_with_index.map do |path, index|
      totals.each_with_object({ 'filename' => path }) do |(name, pair), file|
        file["#{name}_covered"] = index.zero? ? pair.first - 3 : 1
        file["#{name}_total"] = index.zero? ? pair.last - 3 : 1
      end
    end
  end

  def coverage_run(id: 10, event: 'push', conclusion: 'success', attempt: 1)
    { 'id' => id, 'head_sha' => HEAD, 'event' => event, 'conclusion' => conclusion,
      'run_attempt' => attempt, 'created_at' => format('2026-12-06T10:00:%02dZ', id), 'workflow_id' => 9,
      'html_url' => "https://github.com/example/repo/actions/runs/#{id}", 'pull_requests' => [] }
  end

  def coverage_job(status: 'completed', conclusion: 'success')
    { 'id' => 20, 'name' => 'Native coverage', 'status' => status, 'conclusion' => conclusion }
  end

  def coverage_artifact
    { 'id' => 30, 'name' => 'c-coverage-x86_64-attempt-1', 'expired' => false }
  end

  def coverage_manifest
    { 'schema_version' => 1, 'checkout_sha' => HEAD, 'dirty' => false, 'complete' => true,
      'stages' => { 'build' => 0, 'test' => 0, 'report' => 0 },
      'github' => { 'repository' => 'example/repo', 'run_id' => '10', 'run_attempt' => '1', 'event_name' => 'push' },
      'policy' => NativeCoverage::Policy.new(coverage_summary).result }
  end

  def write_coverage_report(directory, manifest = coverage_manifest)
    File.write(File.join(directory, 'index.html'), '<html>coverage</html>')
    File.write(File.join(directory, 'summary.json'), JSON.generate(coverage_summary))
    manifest['files'] = %w[index.html summary.json].to_h do |name|
      [name, Digest::SHA256.file(File.join(directory, name)).hexdigest]
    end
    File.write(File.join(directory, 'manifest.json'), JSON.generate(manifest))
  end

  def checkout_log(sha = HEAD)
    "2026-12-06T10:00:00Z [command]/usr/bin/git log -1 --format='%H'\n2026-12-06T10:00:00Z #{sha}\n"
  end
end

RSpec.configure { |config| config.include CoverageFixtures }
