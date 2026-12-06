# frozen_string_literal: true

require 'uri'

module NativeCoverage
  # Only GET requests; credentials and redirect handling remain with gh.
  class Github
    def initialize(repository, commands)
      @base = "repos/#{repository}"
      @commands = commands
    end

    def get(path)
      parse(@commands.capture('gh', 'api', '--method', 'GET', "#{@base}/#{path}"))
    end

    def list(path, key)
      pages = parse(@commands.capture('gh', 'api', '--method', 'GET', '--paginate', '--slurp', "#{@base}/#{path}"))
      raise Error, 'GitHub search limit reached; select RUN explicitly' if pages.any? do |page|
        page['total_count'].to_i >= 1000
      end

      pages.flat_map { |page| page.fetch(key) }
    end

    def workflow
      get('actions/workflows/ci.yml')
    end

    def runs(head)
      list("actions/workflows/#{workflow.fetch('id')}/runs?head_sha=#{head}&per_page=100", 'workflow_runs')
    end

    def jobs(run, attempt)
      list("actions/runs/#{run}/attempts/#{attempt}/jobs?per_page=100", 'jobs')
    end

    def artifacts(run)
      list("actions/runs/#{run}/artifacts?per_page=100", 'artifacts')
    end

    def logs(job)
      @commands.capture('gh', 'api', '--method', 'GET', "#{@base}/actions/jobs/#{job}/logs")
    end

    def download(artifact, path)
      status = @commands.run(['gh', 'api', '--method', 'GET', "#{@base}/actions/artifacts/#{artifact}/zip"], log: path)
      return if status.zero?

      raise Error, 'Artifact download failed; check gh authentication, Actions read permission, expiry and network'
    end

    private

    def parse(text)
      JSON.parse(text)
    rescue JSON::ParserError => e
      raise Error, "Invalid GitHub response: #{e.message}"
    end
  end
end
