# frozen_string_literal: true

require 'open3'
require 'English'

module NativeCoverage
  class Error < StandardError; end

  # External commands always receive argument arrays, never interpolated shell code.
  class Commands
    def initialize(root)
      @root = root
    end

    def capture(*arguments)
      output, error, status = Open3.capture3(*arguments, chdir: @root)
      raise Error, "#{arguments.first}: #{error.strip}" unless status.success?

      output.strip
    rescue Errno::ENOENT
      raise Error, "#{arguments.first} is unavailable; install it and check PATH"
    end

    def optional(*)
      capture(*)
    rescue Error
      nil
    end

    def run(arguments, log:, environment: {})
      File.open(log, 'w') do |output|
        system(environment, *arguments, chdir: @root, out: output, err: %i[child out])
      end
      $CHILD_STATUS.exitstatus || 1
    rescue Errno::ENOENT => e
      File.write(log, e.message)
      127
    end
  end
end
