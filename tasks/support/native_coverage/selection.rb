# frozen_string_literal: true

module NativeCoverage
  # Never filters failures out before choosing the latest measurement context.
  class Selection
    attr_reader :run, :attempt, :job, :artifact

    def initialize(github, context)
      @github = github
      @context = context
    end

    def resolve
      @run = select_run
      return 'No CI run for HEAD; push a PR or select RUN explicitly' unless @run

      @attempt = @context.attempt || @run.fetch('run_attempt')
      @run = @github.get("actions/runs/#{@run.fetch('id')}/attempts/#{@attempt}")
      resolve_job
    end

    private

    def select_run
      return explicit_run if @context.run

      runs = @github.runs(@context.head).select do |item|
        %w[push schedule pull_request workflow_dispatch].include?(item['event'])
      end
      candidates = select_context(runs)
      candidates.max_by { |item| [item.fetch('created_at'), item.fetch('id')] }
    end

    def explicit_run
      item = @github.get("actions/runs/#{@context.run}")
      raise Error, 'RUN belongs to a different workflow' unless item['workflow_id'] == @github.workflow.fetch('id')

      item
    end

    def select_context(runs)
      direct = runs.reject { |item| item['event'] == 'pull_request' }
      return direct unless direct.empty? || @context.pr

      select_pr(runs)
    end

    def select_pr(runs)
      check_pr_ambiguity!(runs)
      return runs unless @context.pr

      runs.select { |item| item.fetch('pull_requests', []).any? { |pr| pr['number'] == @context.pr } }
    end

    def check_pr_ambiguity!(runs)
      numbers = runs.flat_map { |item| item.fetch('pull_requests', []).map { |pr| pr.fetch('number') } }.uniq
      raise Error, "Multiple PR contexts #{numbers.join(', ')}; select PR or RUN" if numbers.size > 1 && !@context.pr
    end

    def resolve_job
      jobs = @github.jobs(@run.fetch('id'), @attempt).select { |item| item['name'] == 'Native coverage' }
      raise Error, 'Ambiguous Native coverage jobs' if jobs.size > 1

      @job = jobs.first
      return 'No Native coverage job in this attempt; select an earlier ATTEMPT explicitly' unless @job
      return "Native coverage is #{@job['status']}; no older success substituted" unless @job['status'] == 'completed'

      resolve_artifact
    end

    def resolve_artifact
      names = ["c-coverage-x86_64-attempt-#{@attempt}", 'c-coverage']
      candidates = @github.artifacts(@run.fetch('id')).select { |item| names.include?(item['name']) }
      candidates = candidates.reject { |item| item['name'] == 'c-coverage' } if candidates.size > 1
      raise Error, 'Ambiguous coverage artifacts; cannot establish provenance' if candidates.size > 1

      @artifact = candidates.first
      return 'Coverage artifact is absent; inspect the coverage job logs' unless @artifact
      return 'Coverage artifact expired; rerun CI explicitly to obtain a new measurement' if @artifact['expired']

      nil
    end
  end
end
